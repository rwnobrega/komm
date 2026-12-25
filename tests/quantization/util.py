import numpy as np


def uniform_pdf(x, low, high):
    return 1 / (high - low) * (low <= x) * (x <= high)


def gaussian_pdf(x):
    return 1 / np.sqrt(2 * np.pi) * np.exp(-(x**2) / 2)


def laplacian_pdf(x):
    return 1 / np.sqrt(2) * np.exp(-np.sqrt(2) * np.abs(x))


def exponential_pdf(x):  # Absolute value of the Laplacian
    return np.sqrt(2) * np.exp(-np.sqrt(2) * x) * (x >= 0)


def sinusoid_pdf(x):
    return 1 / (np.pi * np.sqrt(1 - x**2)) * (np.abs(x) < 1)


def chi_squared_pdf(x):
    return 1 / np.sqrt(2 * np.pi * x) * np.exp(-x / 2) * (x >= 0)


def student_pdf(x):  # Three degrees of freedom
    return 2 / (np.pi * np.sqrt(3) * (1 + x**2 / 3) ** 2)


def gamma_pdf(x):  # Symmetric version of the chi-squared
    return chi_squared_pdf(np.abs(x)) / 2


def pam_pdf(x):  # 4-PAM with noise variance 0.01
    pdfs = [10 * gaussian_pdf(10 * (x - a)) for a in [-3, -1, 1, 3]]
    return np.mean(pdfs, axis=0)
