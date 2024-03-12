#pragma once
#include <cstddef>

double elapsed();

float* fvecs_read(const char* fname, size_t* d_out, size_t* n_out);

// not very clean, but works as long as sizeof(int) == sizeof(float)
int* ivecs_read(const char* fname, size_t* d_out, size_t* n_out);

void fvecs_write(const char* fname, size_t d_out, size_t n_out, float* data);

// not very clean, but works as long as sizeof(int) == sizeof(float)
void ivecs_write(const char* fname, size_t d_out, size_t n_out, int* data);
