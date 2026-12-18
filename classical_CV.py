# streamlit_colorizer_app.py
import cv2
import numpy as np
from tqdm import tqdm
from scipy import sparse
from typing import Tuple
from matplotlib import pyplot as plt
from scipy.sparse.linalg import spsolve
import scipy
import colorsys
from skimage.restoration import denoise_bilateral

def pixel_index(row, col, width):
    return row * width + col

def adaptive_neighbors(row, col, height, width, luminance_map, base=2, min_range=1, max_range=5):
    patch_radius = 2
    r0 = max(0, row - patch_radius)
    r1 = min(height, row + patch_radius + 1)
    c0 = max(0, col - patch_radius)
    c1 = min(width, col + patch_radius + 1)

    patch = luminance_map[r0:r1, c0:c1]
    local_var = np.var(patch)

    if local_var < 0.001:
        window = base + 2
    elif local_var < 0.01:
        window = base + 1
    else:
        window = base

    window = max(min_range, min(window, max_range))

    neighbor_coords = []
    for i in range(max(0, row - window), min(height, row + window + 1)):
        for j in range(max(0, col - window), min(width, col + window + 1)):
            if i != row or j != col:
                neighbor_coords.append([i, j])
    return neighbor_coords

def flatten_coords(row, col, num_rows):
    return col * num_rows + row

def unflatten_index(index, num_rows):
    r = index % num_rows
    c = int((index - r) / num_rows)
    return (r, c)

def compute_local_affinity(window):
    neighbors = np.array(window.neighbors)
    neighbor_Y = neighbors[:, 2]
    center_Y = window.center[2]
    diff = neighbor_Y - center_Y
    variance = np.var(np.append(neighbor_Y, center_Y))
    variance = max(variance, 1e-6)
    affinity = np.exp(-np.power(diff, 2) / (2.0 * variance))
    affinity = -affinity / np.sum(affinity)
    neighbors[:, 2] = affinity
    return neighbors

class NeighborhoodWindow:
    def __init__(self, radius, center_pixel, yuv_image):
        self.center = [center_pixel[0], center_pixel[1], yuv_image[center_pixel][0]]
        self.radius = radius
        self.neighbors = []
        self._gather_neighbors(yuv_image)

    def _gather_neighbors(self, yuv_image):
        r0 = max(0, self.center[0] - self.radius)
        r1 = min(yuv_image.shape[0], self.center[0] + self.radius + 1)
        c0 = max(0, self.center[1] - self.radius)
        c1 = min(yuv_image.shape[1], self.center[1] + self.radius + 1)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if r == self.center[0] and c == self.center[1]:
                    continue
                self.neighbors.append([r, c, yuv_image[r, c, 0]])

class ProgressiveColorFiller:
    def __init__(self, gray_image_path: str, hint_image_path: str) -> None:
        self.rgb_gray_input = cv2.cvtColor(cv2.imread(gray_image_path), cv2.COLOR_BGR2RGB)
        self.gray_img = self.rgb_gray_input.astype(float) / 255
        self.rgb_hint_input = cv2.cvtColor(cv2.imread(hint_image_path), cv2.COLOR_BGR2RGB)
        self.hint_img = self.rgb_hint_input.astype(float) / 255
        self.intermediate_outputs = []
        self.window_radius = 1
        self.bilateral_win_size = 9
        self.bilateral_sigma_color = 0.05
        self.bilateral_sigma_spatial = 3

    def merge_yuv_to_rgb(self, channel_y, channel_u, channel_v) -> np.ndarray:
        rgb_values = [colorsys.yiq_to_rgb(channel_y[i], channel_u[i], channel_v[i]) for i in range(len(channel_y))]
        rgb_array = np.array(rgb_values)
        final_rgb = np.zeros(self.yuv_image.shape)
        final_rgb[:, :, 0] = rgb_array[:, 0].reshape(self.image_rows, self.image_cols, order='F')
        final_rgb[:, :, 1] = rgb_array[:, 1].reshape(self.image_rows, self.image_cols, order='F')
        final_rgb[:, :, 2] = rgb_array[:, 2].reshape(self.image_rows, self.image_cols, order='F')
        return final_rgb

    def smooth_chrominance_with_guidance(self, U_channel, V_channel, Y_channel):
        Y_norm = (Y_channel - Y_channel.min()) / (Y_channel.max() - Y_channel.min())
        U_smooth = denoise_bilateral(U_channel.reshape(self.image_rows, self.image_cols, order='F'),
                                     win_size=self.bilateral_win_size,
                                     sigma_color=self.bilateral_sigma_color,
                                     sigma_spatial=self.bilateral_sigma_spatial,
                                     channel_axis=None)
        V_smooth = denoise_bilateral(V_channel.reshape(self.image_rows, self.image_cols, order='F'),
                                     win_size=self.bilateral_win_size,
                                     sigma_color=self.bilateral_sigma_color,
                                     sigma_spatial=self.bilateral_sigma_spatial,
                                     channel_axis=None)
        return U_smooth.flatten(order='F'), V_smooth.flatten(order='F')

    def solve_jacobi(self, affinity_matrix, bias_u, bias_v, total_iter: int, log_every: int) -> None:
        diag = affinity_matrix.diagonal()
        rest = affinity_matrix - scipy.sparse.diags(diag)
        solution_u = np.zeros(affinity_matrix.shape[0])
        solution_v = np.zeros(affinity_matrix.shape[0])

        for epoch in tqdm(range(1, total_iter + 1)):
            solution_u = (bias_u - rest.dot(solution_u)) / diag
            solution_v = (bias_v - rest.dot(solution_v)) / diag
            if epoch % log_every == 0:
                self.intermediate_outputs.append(
                    self.merge_yuv_to_rgb(self.y_channel, solution_u, solution_v)
                )

        solution_u, solution_v = self.smooth_chrominance_with_guidance(solution_u, solution_v, self.y_channel)
        final_result = self.merge_yuv_to_rgb(self.y_channel, solution_u, solution_v)
        final_result = np.nan_to_num(final_result, nan=0.0, posinf=1.0, neginf=0.0)
        self.intermediate_outputs.append(final_result)

    def colorize(self, max_iterations: int = 500, save_interval: int = 100) -> None:
        self.image_rows, self.image_cols, _ = self.gray_img.shape
        total_pixels = self.image_rows * self.image_cols

        Y, _, _ = colorsys.rgb_to_yiq(self.gray_img[:, :, 0], self.gray_img[:, :, 1], self.gray_img[:, :, 2])
        _, U, V = colorsys.rgb_to_yiq(self.hint_img[:, :, 0], self.hint_img[:, :, 1], self.hint_img[:, :, 2])

        hint_mask = (abs(U) + abs(V)) > 0.0001
        self.yuv_image = np.dstack((Y, U, V))
        self.y_channel = self.yuv_image[:, :, 0].reshape(total_pixels, order='F')

        weight_entries = []
        for col in tqdm(range(self.image_cols)):
            for row in range(self.image_rows):
                center = (row, col)
                window = NeighborhoodWindow(self.window_radius, center, self.yuv_image)
                if not hint_mask[row, col]:
                    weighted_neighbors = compute_local_affinity(window)
                    for neighbor in weighted_neighbors:
                        weight_entries.append([window.center, (neighbor[0], neighbor[1]), neighbor[2]])
                weight_entries.append([window.center, center, 1.0])

        flat_triplets = [
            [flatten_coords(e[0][0], e[0][1], self.image_rows),
             flatten_coords(e[1][0], e[1][1], self.image_rows),
             e[2]]
            for e in weight_entries
        ]

        rows_cols = np.array(flat_triplets, dtype=np.int32)[:, 0:2]
        values = np.array(flat_triplets, dtype=np.float64)[:, 2]
        affinity_matrix = scipy.sparse.csr_matrix((values, (rows_cols[:, 0], rows_cols[:, 1])), shape=(total_pixels, total_pixels))

        bias_u = np.zeros(total_pixels)
        bias_v = np.zeros(total_pixels)
        idx_colored = np.nonzero(hint_mask.reshape(total_pixels, order='F'))

        flat_u = self.yuv_image[:, :, 1].reshape(total_pixels, order='F')
        flat_v = self.yuv_image[:, :, 2].reshape(total_pixels, order='F')
        bias_u[idx_colored] = flat_u[idx_colored]
        bias_v[idx_colored] = flat_v[idx_colored]

        self.solve_jacobi(affinity_matrix, bias_u, bias_v, max_iterations, save_interval)
