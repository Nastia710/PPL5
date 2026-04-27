#include <iostream>
#include <iomanip>
#include <climits>
#include <cstdlib>
#include <ctime>
#include <omp.h>

using namespace std;

static const int ROWS    = 2000;
static const int COLS    = 2000;
static const int MIN_ROW = 40;   // this row must always win

static int A[ROWS][COLS];

void fillArray()
{
    srand(static_cast<unsigned>(time(nullptr)));
    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++)
            A[i][j] = rand() % 201 - 100;

    for (int j = 0; j < COLS; j++)
        A[MIN_ROW][j] = -100;

    cout << "  >> Array Initialized. Row " << MIN_ROW << " is set to -100.\n"
         << "  >> Expected minimum value: " << (long long)(-100) * COLS << "\n";
}

long long totalSum(int numThreads)
{
    long long sum = 0;
    double t1 = omp_get_wtime();
    #pragma omp parallel for reduction(+:sum) num_threads(numThreads) schedule(static)
    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++)
            sum += A[i][j];
    double t2 = omp_get_wtime();
    #pragma omp critical(console_print)
    {
        cout << " [Task 1: Sum] Threads: " << numThreads 
             << " | Time: " << fixed << setprecision(5) << (t2 - t1) << " s"
             << " | Total: " << sum << "\n";
    }
    return sum;
}

void minRowSum(int numThreads, int &outRow, long long &outMin)
{
    outMin = LLONG_MAX;
    outRow = -1;
    double t1 = omp_get_wtime();
    #pragma omp parallel num_threads(numThreads)
    {
        long long localMin = LLONG_MAX;
        int localRow = -1;
        #pragma omp for
        for (int i = 0; i < ROWS; i++)
        {
            long long rowSum = 0;
            for (int j = 0; j < COLS; j++)
                rowSum += A[i][j];
            if (rowSum < localMin)
            {
                localMin = rowSum;
                localRow = i;
            }
        }
        #pragma omp critical
        {
            if (localMin < outMin)
            {
                outMin = localMin;
                outRow = localRow;
            }
        }
    }
    double t2 = omp_get_wtime();
    #pragma omp critical(console_print)
    {
        cout << " [Task 2: Min] Threads: " << numThreads 
             << " | Time: " << fixed << setprecision(5) << (t2 - t1) << " s"
             << " | MinRow: " << outRow << " | MinVal: " << outMin
             << (outRow == MIN_ROW ? " (Status: MATCH)" : " (Status: ERROR)") << "\n";
    }
}

void runBoth(int numThreads)
{
    cout << "\n----- Testing with " << numThreads << " threads -----\n"
    << "\n";
    omp_set_nested(1);
    int       minRow = -1;
    long long minVal = 0;
    long long sumVal = 0;
    double t1 = omp_get_wtime();
    #pragma omp parallel sections num_threads(2)
    {
        #pragma omp section
        { sumVal = totalSum(numThreads); }
        #pragma omp section
        { minRowSum(numThreads, minRow, minVal); }
    }
    double t2 = omp_get_wtime();
    cout << "\n";
    cout << "  Sections completed in: " << fixed << setprecision(5) << (t2 - t1) << " s\n";
    cout << "  FINAL RESULTS -> Sum: " << sumVal 
         << " | MinRow: " << minRow 
         << " | MinVal: " << minVal << "\n";
}

int main()
{
    cout << "Two-dimensional array: " << ROWS << " x " << COLS << "\n";
    fillArray();

    int threadCounts[] = {1, 2, 4, 8};
    for (int tc : threadCounts)
        runBoth(tc);

    return 0;
}