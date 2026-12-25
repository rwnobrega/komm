import numpy as np


def uniform_pdf(x, peak):
    return 1 / (2 * peak) * (np.abs(x) <= peak)


def gaussian_pdf(x):
    return 1 / np.sqrt(2 * np.pi) * np.exp(-(x**2) / 2)


def laplacian_pdf(x):
    return 1 / np.sqrt(2) * np.exp(-np.sqrt(2) * np.abs(x))


def sinusoid_pdf(x):
    return 1 / (np.pi * np.sqrt(1 - x**2)) * (np.abs(x) < 1)


def chi_squared_pdf(x):
    return 1 / np.sqrt(2 * np.pi * x) * np.exp(-x / 2) * (x >= 0)


def student_pdf(x):  # Three degrees of freedom
    return 2 / (np.pi * np.sqrt(3) * (1 + x**2 / 3) ** 2)
