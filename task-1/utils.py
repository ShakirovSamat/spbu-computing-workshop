import numpy
import random

#Спектральный критерий обусловленности. За число обусловленности
#матрицы принимается величина conds = ‖A‖ · ‖A−1‖ и conds > 104 —
#признак плохой обусловленности

def cond_s(matrix):
    A = numpy.array(matrix)
    return numpy.linalg.cond(A)


#Объемный критерий (критерий Ортеги) (≈ отношение объема
#параллелепипеда, построенного на строках матрицы как на ребрах, к
#объему прямоугольного параллелепипеда с теми же ребрами):

def cond_v(matrix):
    A = numpy.array(matrix)

    det = abs(numpy.linalg.det(A))
    if det == 0:
        return numpy.inf

    res = 1
    rows = A.shape[0]
    for i in range(rows):
        res *= numpy.sqrt(numpy.sum(A[i]**2))

    return res / det


#Угловой критерий (≈ величина, обратная синусу наименьшего из
#углов, образованных (N − 1)-мерными гранями на ребрах am, m ̸= n, и
#оставшимся ребром an)

def cond_a(matrix):
    A = numpy.array(matrix)

    inv_A = numpy.linalg.inv(A)
    cond = 0
    for i in range(A.shape[0]):
        a_n = A[i]
        c_n = inv_A[:, i]
        cur_cond = numpy.linalg.norm(a_n) * numpy.linalg.norm(c_n)
        cond = max(cur_cond, cond) 
    return cond

def create_random_matrix(rows: int, columns: int = None):
    if columns is None:
        columns = rows

    matrix = []
    for i in range(rows):
        row = []
        for j in range(columns):
            row.append(random.randint(1, 100) / random.randint(1, 100))
        matrix.append(row)

    return matrix

def print_system(matrix: numpy.ndarray, x: numpy.ndarray, b: numpy.ndarray, precision: int = 2):
    rows, cols = matrix.shape

    for i in range(rows):
        row_str = " ".join(f"{matrix[i][j]:8.{precision}f}" for j in range(cols))
        x_str = f"| x{i+1} = {x[i]:8.{precision}f}"
        b_str = f"| b = {b[i]:8.{precision}f}"
        print(f"[ {row_str} ] {x_str} {b_str}")