// float3 ve kuaterniyon için gereken en az işlem.
#pragma once

#include <cuda_runtime.h>

#include <cmath>

__host__ __device__ inline float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__host__ __device__ inline float3 operator*(float s, float3 a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
__host__ __device__ inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline float length(float3 a) { return sqrtf(dot(a, a)); }

// Kuaterniyonlar birim ve (x, y, z, w) sıralıdır; w skalerdir.
__host__ __device__ inline float4 conjugate(float4 q) { return make_float4(-q.x, -q.y, -q.z, q.w); }
__host__ __device__ inline float3 rotate(float4 q, float3 v) {
    const float3 u = make_float3(q.x, q.y, q.z);
    const float3 t = 2.0f * cross(u, v);
    return v + q.w * t + cross(u, t);
}
// Önce q, sonra p dönüşü.
__host__ __device__ inline float4 multiply(float4 p, float4 q) {
    const float3 u = make_float3(p.x, p.y, p.z), v = make_float3(q.x, q.y, q.z);
    const float3 w = p.w * v + q.w * u + cross(u, v);
    return make_float4(w.x, w.y, w.z, p.w * q.w - dot(u, v));
}
