#include <iostream>
#include <vector>
#include <omp.h>
#include <random>
#include <iomanip>
#include <cstdlib> 

using namespace std;

long long calculateTotalSum(const vector<vector<int>>& matrix) {
    long long total_sum = 0;
    int rows = static_cast<int>(matrix.size());

#pragma omp parallel for reduction(+:total_sum)
    for (int i = 0; i < rows; ++i) {
        int cols = static_cast<int>(matrix[i].size());
        for (int j = 0; j < cols; ++j) {
            total_sum += matrix[i][j];
        }
    }
    return total_sum;
}

void findMinRowSum(const vector<vector<int>>& matrix, int& out_min_row, long long& out_min_sum) {
    long long global_min_sum = 9223372036854775807; 
    int global_min_row = -1;
    int rows = static_cast<int>(matrix.size());

    #pragma omp parallel for
    for (int i = 0; i < rows; ++i) {
        long long current_row_sum = 0;
        int cols = static_cast<int>(matrix[i].size());
        for (int j = 0; j < cols; ++j) {
            current_row_sum += matrix[i][j];
        }

        #pragma omp critical
        {
            if (current_row_sum < global_min_sum) {
                global_min_sum = current_row_sum;
                global_min_row = i;
            }
        }
    }

    out_min_row = global_min_row;
    out_min_sum = global_min_sum;
}

int main() {
    system("chcp 1251 > nul");

    int num_threads;
    cout << "Введіть кількість потоків: ";
    cin >> num_threads;

    if (num_threads <= 0) {
        cout << "Помилка: кількість потоків має бути більшою за 0." << endl;
        return 1;
    }

    const int ROWS = 10000;
    const int COLS = 10000;

    cout << "Генерація матриці " << ROWS << "x" << COLS << "..." << endl;
    vector<vector<int>> matrix(ROWS, vector<int>(COLS));

    mt19937 gen(42); 
    uniform_int_distribution<> dis(1, 100);
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            matrix[i][j] = dis(gen);
        }
    }

    omp_set_num_threads(num_threads);

    long long total_sum = 0;
    int min_row = -1;
    long long min_sum = 0;

    cout << "Запуск обчислень..." << endl;

    double start_time = omp_get_wtime();


    omp_set_nested(1); 
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            total_sum = calculateTotalSum(matrix);
        }

        #pragma omp section
        {
            findMinRowSum(matrix, min_row, min_sum);
        }
    }

    double end_time = omp_get_wtime();

    cout << "---------------------------------------" << endl;
    cout << "Загальна сума: " << total_sum << endl;
    cout << "Мінімальна сума в рядку " << min_row << " (" << min_sum << ")" << endl;
    cout << "Час виконання: " << fixed << setprecision(4) << (end_time - start_time) << " секунд" << endl;

    return 0;
}