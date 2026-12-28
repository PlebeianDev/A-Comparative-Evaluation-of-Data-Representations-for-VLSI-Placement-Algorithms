import sys
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import polars as pl
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import LinearOperator, bicgstab


def core_bounds(rows):
    return (min(row['x_min'] for row in rows),
            max(row['x_max'] for row in rows),
            min(row['coordinate'] for row in rows),
            max(row['coordinate'] + row['height'] for row in rows))


def pin_layout(design):
    ptr = design['net_ptr']
    degree = np.diff(ptr)
    return np.repeat(np.arange(len(degree), dtype=np.int32), degree), degree


def initial_place(design, movable, max_iterations=30, max_fanout=200):
    pin_net, degree = pin_layout(design)
    active_net = (degree >= 2) & (degree <= max_fanout)
    net_map = np.full(len(degree), -1, dtype=np.int32)
    net_map[active_net] = np.arange(np.count_nonzero(active_net), dtype=np.int32)
    keep = active_net[pin_net]
    pin_net = net_map[pin_net[keep]]
    pin_cell = design['pin_cell'][keep]
    offset_x = design['pin_offset_x'][keep]
    offset_y = design['pin_offset_y'][keep]
    weight = 1.0 / degree[np.repeat(np.arange(len(degree)), degree)][keep]

    cell_map = np.full(len(design['x']), -1, dtype=np.int32)
    cell_map[movable] = np.arange(len(movable), dtype=np.int32)
    pin_variable = cell_map[pin_cell]
    moving_pin = pin_variable >= 0
    cell_var = pin_variable[moving_pin]
    net_var = len(movable) + pin_net
    moving_net_var = net_var[moving_pin]
    moving_weight = weight[moving_pin]
    variable_count = len(movable) + np.count_nonzero(active_net)

    diagonal = np.bincount(cell_var, moving_weight, minlength=variable_count)
    diagonal += np.bincount(net_var, weight, minlength=variable_count)
    x_min, x_max, y_min, y_max = core_bounds(design['rows'])
    anchor = max(float(diagonal.max(initial=1.0)) * 1e-6, 1e-9)
    diagonal[:len(movable)] += anchor

    def matrix_vector(vector):
        result = diagonal * vector
        difference = moving_weight * (vector[cell_var] - vector[moving_net_var])
        result += np.bincount(cell_var, difference, minlength=variable_count)
        result += np.bincount(moving_net_var, -difference, minlength=variable_count)
        result[cell_var] -= moving_weight * vector[cell_var]
        result[moving_net_var] -= moving_weight * vector[moving_net_var]
        return result

    matrix = LinearOperator((variable_count, variable_count), matvec=matrix_vector, dtype=np.float64)

    def solve(axis, offsets, low, high):
        coordinates = design[axis] + design['width' if axis == 'x' else 'height'] * 0.5
        rhs = np.zeros(variable_count)
        moving_offset = offsets[moving_pin]
        rhs += np.bincount(cell_var, -moving_weight * moving_offset, minlength=variable_count)
        rhs += np.bincount(moving_net_var, moving_weight * moving_offset, minlength=variable_count)
        fixed_pin = ~moving_pin
        fixed_position = coordinates[pin_cell[fixed_pin]] + offsets[fixed_pin]
        rhs += np.bincount(net_var[fixed_pin], weight[fixed_pin] * fixed_position,
                           minlength=variable_count)
        center = 0.5 * (low + high)
        rhs[:len(movable)] += anchor * center
        guess = np.full(variable_count, center)
        guess[:len(movable)] = np.clip(coordinates[movable], low, high)
        solution, status = bicgstab(matrix, rhs, x0=guess, rtol=1e-4,
                                    atol=0.0, maxiter=max_iterations)
        if status < 0 or not np.isfinite(solution).all():
            raise RuntimeError(f'BiCGSTAB failed for {axis} with status {status}')
        return np.clip(solution[:len(movable)], low, high), status

    x, x_status = solve('x', offset_x, x_min, x_max)
    y, y_status = solve('y', offset_y, y_min, y_max)
    return x, y, {'initial_x_status': x_status, 'initial_y_status': y_status}


class Wirelength:
    def __init__(self, design, movable):
        self.pin_net, self.degree = pin_layout(design)
        self.starts = design['net_ptr'][:-1]
        self.cells = design['pin_cell']
        self.offset_x = design['pin_offset_x']
        self.offset_y = design['pin_offset_y']
        self.fixed = design['fixed'][self.cells]
        self.movable_map = np.full(len(design['x']), -1, dtype=np.int32)
        self.movable_map[movable] = np.arange(len(movable), dtype=np.int32)
        self.pin_movable = self.movable_map[self.cells]
        self.fixed_x = design['x'] + design['width'] * 0.5
        self.fixed_y = design['y'] + design['height'] * 0.5
        self.moving = self.pin_movable >= 0
        self.moving_cell = self.pin_movable[self.moving]
        self.pin_x = self.fixed_x[self.cells] + self.offset_x
        self.pin_y = self.fixed_y[self.cells] + self.offset_y
        self.valid_net = self.degree >= 2
        self.pin_net_series = pl.Series('net', self.pin_net)

    def positions(self, x, y):
        self.pin_x[self.moving] = x[self.moving_cell] + self.offset_x[self.moving]
        self.pin_y[self.moving] = y[self.moving_cell] + self.offset_y[self.moving]
        return self.pin_x, self.pin_y

    def hpwl(self, x, y):
        pin_x, pin_y = self.positions(x, y)
        maximum_x = np.maximum.reduceat(pin_x, self.starts)
        minimum_x = np.minimum.reduceat(pin_x, self.starts)
        maximum_y = np.maximum.reduceat(pin_y, self.starts)
        minimum_y = np.minimum.reduceat(pin_y, self.starts)
        return float(np.sum((maximum_x - minimum_x + maximum_y - minimum_y)[self.valid_net]))

    def cost_gradient(self, x, y, gamma):
        pin_x, pin_y = self.positions(x, y)
        bounds = pl.DataFrame({'net': self.pin_net_series, 'x': pin_x, 'y': pin_y}).group_by(
            'net', maintain_order=True
        ).agg(
            pl.col('x').max().alias('maximum_x'), pl.col('x').min().alias('minimum_x'),
            pl.col('y').max().alias('maximum_y'), pl.col('y').min().alias('minimum_y')
        )
        maximum_x, minimum_x = bounds['maximum_x'].to_numpy(), bounds['minimum_x'].to_numpy()
        maximum_y, minimum_y = bounds['maximum_y'].to_numpy(), bounds['minimum_y'].to_numpy()
        positive_x = np.exp(np.clip((pin_x - maximum_x[self.pin_net]) / gamma, -50, 0))
        negative_x = np.exp(np.clip((minimum_x[self.pin_net] - pin_x) / gamma, -50, 0))
        positive_y = np.exp(np.clip((pin_y - maximum_y[self.pin_net]) / gamma, -50, 0))
        negative_y = np.exp(np.clip((minimum_y[self.pin_net] - pin_y) / gamma, -50, 0))
        totals = pl.DataFrame({
            'net': self.pin_net_series,
            'positive_x': positive_x, 'negative_x': negative_x,
            'weighted_positive_x': pin_x * positive_x,
            'weighted_negative_x': pin_x * negative_x,
            'positive_y': positive_y, 'negative_y': negative_y,
            'weighted_positive_y': pin_y * positive_y,
            'weighted_negative_y': pin_y * negative_y
        }).group_by('net', maintain_order=True).sum()

        def gradient(axis, position, positive, negative):
            sum_positive = totals[f'positive_{axis}'].to_numpy()
            sum_negative = totals[f'negative_{axis}'].to_numpy()
            average_positive = totals[f'weighted_positive_{axis}'].to_numpy() / sum_positive
            average_negative = totals[f'weighted_negative_{axis}'].to_numpy() / sum_negative
            values = positive / sum_positive[self.pin_net] * (
                1 + (position - average_positive[self.pin_net]) / gamma
            ) + negative / sum_negative[self.pin_net] * (
                -1 + (position - average_negative[self.pin_net]) / gamma
            )
            values *= self.valid_net[self.pin_net]
            return values

        gradient_x = gradient('x', pin_x, positive_x, negative_x)
        gradient_y = gradient('y', pin_y, positive_y, negative_y)
        size = len(x)
        gx = np.bincount(self.moving_cell, gradient_x[self.moving], minlength=size)
        gy = np.bincount(self.moving_cell, gradient_y[self.moving], minlength=size)
        hpwl = float(np.sum((maximum_x - minimum_x + maximum_y - minimum_y)[self.valid_net]))
        return 0.0, gx, gy, hpwl


class Density:
    def __init__(self, design, movable, grid_count=256):
        self.movable = movable
        self.width = design['width'][movable]
        self.height = design['height'][movable]
        self.area = self.width * self.height
        self.x_min, self.x_max, self.y_min, self.y_max = core_bounds(design['rows'])
        self.nx = self.ny = grid_count
        self.bin_width = (self.x_max - self.x_min) / self.nx
        self.bin_height = (self.y_max - self.y_min) / self.ny
        bin_area = self.bin_width * self.bin_height
        fixed = np.flatnonzero(design['fixed'])
        fixed_x = design['x'][fixed] + design['width'][fixed] * 0.5
        fixed_y = design['y'][fixed] + design['height'][fixed] * 0.5
        fixed_area = design['width'][fixed] * design['height'][fixed]
        inside = ((fixed_x >= self.x_min) & (fixed_x <= self.x_max) &
                  (fixed_y >= self.y_min) & (fixed_y <= self.y_max))
        blocked = self.deposit(fixed_x[inside], fixed_y[inside], fixed_area[inside])
        free_area = np.maximum(bin_area - blocked, 0.0)
        self.capacity = free_area * design['target_density']
        ky = np.pi * np.arange(self.ny) / (self.y_max - self.y_min)
        kx = np.pi * np.arange(self.nx) / (self.x_max - self.x_min)
        self.laplacian = ky[:, None] ** 2 + kx[None, :] ** 2
        self.laplacian[0, 0] = 1.0

    def indices(self, x, y):
        u = np.clip((x - self.x_min) / self.bin_width - 0.5, 0, self.nx - 1.000001)
        v = np.clip((y - self.y_min) / self.bin_height - 0.5, 0, self.ny - 1.000001)
        ix, iy = u.astype(np.int32), v.astype(np.int32)
        return ix, iy, u - ix, v - iy

    def deposit(self, x, y, charge):
        if not len(x):
            return np.zeros((self.ny, self.nx))
        ix, iy, fx, fy = self.indices(x, y)
        ix1, iy1 = np.minimum(ix + 1, self.nx - 1), np.minimum(iy + 1, self.ny - 1)
        grid = np.bincount(iy * self.nx + ix, charge * (1 - fx) * (1 - fy),
                           minlength=self.nx * self.ny)
        grid += np.bincount(iy * self.nx + ix1, charge * fx * (1 - fy),
                            minlength=self.nx * self.ny)
        grid += np.bincount(iy1 * self.nx + ix, charge * (1 - fx) * fy,
                            minlength=self.nx * self.ny)
        grid += np.bincount(iy1 * self.nx + ix1, charge * fx * fy,
                            minlength=self.nx * self.ny)
        return grid.reshape(self.ny, self.nx)

    def cost_gradient(self, x, y):
        demand = self.deposit(x, y, self.area)
        overflow = float(np.maximum(demand - self.capacity, 0).sum() / self.area.sum())
        rho = (demand - self.capacity) / (self.bin_width * self.bin_height)
        rho -= rho.mean()
        transformed = dctn(rho, type=2, norm='ortho')
        transformed[0, 0] = 0.0
        potential = idctn(transformed / self.laplacian, type=2, norm='ortho')
        field_y, field_x = np.gradient(potential, self.bin_height, self.bin_width)
        gx = self.interpolate(field_x, x, y) * self.area
        gy = self.interpolate(field_y, x, y) * self.area
        return 0.0, gx, gy, overflow

    def interpolate(self, grid, x, y):
        ix, iy, fx, fy = self.indices(x, y)
        ix1, iy1 = np.minimum(ix + 1, self.nx - 1), np.minimum(iy + 1, self.ny - 1)
        return (grid[iy, ix] * (1 - fx) * (1 - fy) +
                grid[iy, ix1] * fx * (1 - fy) +
                grid[iy1, ix] * (1 - fx) * fy +
                grid[iy1, ix1] * fx * fy)


def legalize_bounds(x, y, width, height, bounds):
    x_min, x_max, y_min, y_max = bounds
    return (np.clip(x, x_min + width * 0.5, x_max - width * 0.5),
            np.clip(y, y_min + height * 0.5, y_max - height * 0.5))


def place(design, movable, max_iterations=2000, overflow_target=0.10,
          grid_count=256, initial_iterations=30, density_scale=100.0,
          measurements=None):
    phase = measurements.phase if measurements else lambda _name: nullcontext()
    with phase('initial_place'):
        x, y, phases = initial_place(design, movable, initial_iterations)
    with phase('setup'):
        wirelength = Wirelength(design, movable)
        density = Density(design, movable, grid_count)
        width, height = design['width'][movable], design['height'][movable]
        bounds = core_bounds(design['rows'])
        x, y = legalize_bounds(x, y, width, height, bounds)
        pin_count = np.bincount(design['pin_cell'], minlength=len(design['x']))[movable]
        preconditioner = np.maximum(pin_count, 1.0)
        gamma = max(density.bin_width, density.bin_height) * 0.5

    optimization_start = perf_counter()
    wirelength_gradient_wall_s = density_gradient_wall_s = 0.0
    with phase('optimization_initialization'):
        start = perf_counter()
        _, wire_gx, wire_gy, hpwl = wirelength.cost_gradient(x, y, gamma)
        wirelength_gradient_wall_s += perf_counter() - start
        start = perf_counter()
        _, density_gx, density_gy, overflow = density.cost_gradient(x, y)
        density_gradient_wall_s += perf_counter() - start
        wire_norm = np.abs(wire_gx).sum() + np.abs(wire_gy).sum()
        density_norm = np.abs(density_gx).sum() + np.abs(density_gy).sum()
        penalty = density_scale * wire_norm / max(density_norm, 1e-12)
        nesterov_t = 1.0
        scaled_gx = (wire_gx + penalty * density_gx) / preconditioner
        scaled_gy = (wire_gy + penalty * density_gy) / preconditioner
        gradient_scale = np.median(np.hypot(scaled_gx, scaled_gy))
        step = 0.01 * max(bounds[1] - bounds[0], bounds[3] - bounds[2]) / max(gradient_scale, 1e-12)
        initial_hpwl, initial_overflow = hpwl, overflow
        history = []
        state = pl.DataFrame({
            'x': x, 'y': y, 'previous_x': x.copy(), 'previous_y': y.copy(),
            'momentum_x': x.copy(), 'momentum_y': y.copy(),
            'scaled_gx': scaled_gx, 'scaled_gy': scaled_gy,
            'x_lower': bounds[0] + width * 0.5, 'x_upper': bounds[1] - width * 0.5,
            'y_lower': bounds[2] + height * 0.5, 'y_upper': bounds[3] - height * 0.5
        })

    with phase('optimization'):
        for iteration in range(1, max_iterations + 1):
            candidates = state.select(
                pl.max_horizontal(
                    'x_lower', pl.min_horizontal('x_upper', pl.col('momentum_x') - step * pl.col('scaled_gx'))
                ).alias('x'),
                pl.max_horizontal(
                    'y_lower', pl.min_horizontal('y_upper', pl.col('momentum_y') - step * pl.col('scaled_gy'))
                ).alias('y')
            )
            candidate_x, candidate_y = candidates['x'].to_numpy(), candidates['y'].to_numpy()
            start = perf_counter()
            _, next_wire_gx, next_wire_gy, next_hpwl = wirelength.cost_gradient(
                candidate_x, candidate_y, gamma
            )
            wirelength_gradient_wall_s += perf_counter() - start
            start = perf_counter()
            _, next_density_gx, next_density_gy, next_overflow = density.cost_gradient(
                candidate_x, candidate_y
            )
            density_gradient_wall_s += perf_counter() - start
            next_scaled_gx = (next_wire_gx + penalty * next_density_gx) / preconditioner
            next_scaled_gy = (next_wire_gy + penalty * next_density_gy) / preconditioner
            displacement = np.hypot(
                candidate_x - state['momentum_x'].to_numpy(),
                candidate_y - state['momentum_y'].to_numpy()
            )
            gradient_change = np.hypot(
                next_scaled_gx - state['scaled_gx'].to_numpy(),
                next_scaled_gy - state['scaled_gy'].to_numpy()
            )
            lipschitz_step = np.linalg.norm(displacement) / max(np.linalg.norm(gradient_change), 1e-12)
            step = float(np.clip(lipschitz_step, step * 0.5, step * 1.5))

            reference = max(hpwl * 1e-4, 1.0)
            progress = (next_hpwl - hpwl) / reference
            coefficient = 1.05 if progress < 0 else max(0.95, 1.05 ** (1 - progress))
            penalty *= coefficient
            next_t = 0.5 * (1 + np.sqrt(1 + 4 * nesterov_t * nesterov_t))
            momentum = (nesterov_t - 1) / next_t
            state = state.with_columns(
                pl.Series('_candidate_x', candidate_x), pl.Series('_candidate_y', candidate_y),
                pl.Series('_next_scaled_gx', next_scaled_gx),
                pl.Series('_next_scaled_gy', next_scaled_gy)
            ).with_columns(
                pl.max_horizontal(
                    'x_lower', pl.min_horizontal(
                        'x_upper', pl.col('_candidate_x') + momentum *
                        (pl.col('_candidate_x') - pl.col('previous_x'))
                    )
                ).alias('_momentum_x'),
                pl.max_horizontal(
                    'y_lower', pl.min_horizontal(
                        'y_upper', pl.col('_candidate_y') + momentum *
                        (pl.col('_candidate_y') - pl.col('previous_y'))
                    )
                ).alias('_momentum_y')
            ).with_columns(
                pl.col('_candidate_x').alias('x'), pl.col('_candidate_y').alias('y'),
                pl.col('_candidate_x').alias('previous_x'),
                pl.col('_candidate_y').alias('previous_y'),
                pl.col('_momentum_x').alias('momentum_x'),
                pl.col('_momentum_y').alias('momentum_y'),
                pl.col('_next_scaled_gx').alias('scaled_gx'),
                pl.col('_next_scaled_gy').alias('scaled_gy')
            ).drop('_candidate_x', '_candidate_y', '_next_scaled_gx', '_next_scaled_gy',
                   '_momentum_x', '_momentum_y')
            hpwl, overflow, nesterov_t = next_hpwl, next_overflow, next_t
            if iteration == 1 or iteration % 10 == 0 or overflow <= overflow_target:
                history.append((iteration, hpwl, overflow, penalty, step))
            if iteration == 1 or iteration % 25 == 0 or overflow <= overflow_target:
                print(f'iteration={iteration} hpwl={hpwl:.0f} overflow={overflow:.4f}',
                      file=sys.stderr, flush=True)
            if iteration >= 20 and overflow <= overflow_target:
                break

    optimization = perf_counter() - optimization_start
    result = {
        'id': movable.copy(), 'name': design['names'][movable].copy(),
        'x': state['x'].to_numpy() - width * 0.5,
        'y': state['y'].to_numpy() - height * 0.5
    }
    phases.update({
        'optimization_total_wall_s': optimization,
        'wirelength_gradient_wall_s': wirelength_gradient_wall_s,
        'density_gradient_wall_s': density_gradient_wall_s,
        'position_update_wall_s': max(
            0.0, optimization - wirelength_gradient_wall_s - density_gradient_wall_s
        ),
        'wirelength_gradient_evaluations': iteration + 1,
        'density_fft_evaluations': iteration + 1,
        'position_updates': iteration, 'dataframe_state_updates': iteration,
        'iterations': iteration,
        'initial_hpwl': initial_hpwl, 'hpwl': hpwl,
        'initial_overflow': initial_overflow, 'overflow': overflow,
        'density_penalty': penalty, 'history': history
    })
    return result, phases
