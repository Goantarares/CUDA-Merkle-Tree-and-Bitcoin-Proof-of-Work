#include <stdio.h>
#include <stdint.h>
#include "utils.h"
#include <string.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#define MAX_NONCE 4294967295
#define THREADS_PER_BLOCK 256
#define MAX_TRANSACTIONS 1024
#define NUM_TOTAL_THREADS 16384



// CUDA sprintf alternative for nonce finding. Converts integer to its string representation. Returns string's length.
__device__ int intToString(uint64_t num, char* out) {
    if (num == 0) {
        out[0] = '0';
        out[1] = '\0';
        return 1;
    }

    int i = 0;
    while (num != 0) {
        int digit = num % 10;
        num /= 10;
        out[i++] = '0' + digit;
    }

    // Reverse the string
    for (int j = 0; j < i / 2; j++) {
        char temp = out[j];
        out[j] = out[i - j - 1];
        out[i - j - 1] = temp;
    }
    out[i] = '\0';
    return i;
}

// CUDA strlen implementation.
__host__ __device__ size_t d_strlen(const char *str) {
    if (str == NULL) return 0;
    
    size_t len = 0;
    while (str[len] != '\0') {
        len++;
    }
    return len;
}

// CUDA strcpy implementation.
__device__ void d_strcpy(char *dest, const char *src){
    if (dest == NULL || src == NULL) return;
    
    int i = 0;
    while ((dest[i] = src[i]) != '\0') {
        i++;
    }
}

// CUDA strcat implementation.
__device__ void d_strcat(char *dest, const char *src){
    if (dest == NULL || src == NULL) return;
    
    while (*dest != '\0') {
        dest++;
    }
    while (*src != '\0') {
        *dest = *src;
        dest++;
        src++;
    }
    *dest = '\0';
}

// Compute SHA256 and convert to hex
__host__ __device__ void apply_sha256(const BYTE *input, BYTE *output) {
    size_t input_length = d_strlen((const char *)input);
    SHA256_CTX ctx;
    BYTE buf[SHA256_BLOCK_SIZE];
    const char hex_chars[] = "0123456789abcdef";

    sha256_init(&ctx);
    sha256_update(&ctx, input, input_length);
    sha256_final(&ctx, buf);

    for (size_t i = 0; i < SHA256_BLOCK_SIZE; i++) {
        output[i * 2]     = hex_chars[(buf[i] >> 4) & 0x0F];  // High nibble
        output[i * 2 + 1] = hex_chars[buf[i] & 0x0F];         // Low nibble
    }
    output[SHA256_BLOCK_SIZE * 2] = '\0'; // Null-terminate
}


// Compare two hashes
__host__ __device__ int compare_hashes(BYTE* hash1, BYTE* hash2) {
    for (int i = 0; i < SHA256_HASH_SIZE; i++) {
        if (hash1[i] < hash2[i]) {
            return -1; // hash1 is lower
        } else if (hash1[i] > hash2[i]) {
            return 1; // hash2 is lower
        }
    }
    return 0; // hashes are equal
}


__global__ void hash_transactions_kernel(BYTE* transactions, int transaction_size, BYTE* hashes, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        apply_sha256(transactions + idx * transaction_size, hashes + idx * SHA256_HASH_SIZE);
    }
}

// TODO 1: Implement this function in CUDA
__global__ void hash_pairs_kernel(BYTE *hashes_in, BYTE *hashes_out, int num_hashes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int index1 = idx * 2;
    int index2 = index1 + 1;

    if (index1 >= num_hashes) return;

    BYTE combined[2 * SHA256_HASH_SIZE + 1];

    d_strcpy((char*)combined, (const char*)(hashes_in + index1 * SHA256_HASH_SIZE));

    if (index2 < num_hashes) {
        d_strcat((char*)combined, (const char*)(hashes_in + index2 * SHA256_HASH_SIZE));
    } else {
        d_strcat((char*)combined, (const char*)(hashes_in + index1 * SHA256_HASH_SIZE));
    }

    apply_sha256(combined, hashes_out + idx * SHA256_HASH_SIZE);
}

void construct_merkle_root(int transaction_size, BYTE *transactions, int max_transactions_in_a_block, int n, BYTE merkle_root[SHA256_HASH_SIZE]) {
    BYTE *d_transactions, *d_hashes[2];
    BYTE *h_level = (BYTE*)malloc(max_transactions_in_a_block * SHA256_HASH_SIZE);
    int current = 0, num_hashes = n;

    cudaMalloc(&d_transactions, transaction_size * max_transactions_in_a_block);
    cudaMemcpy(d_transactions, transactions, transaction_size * max_transactions_in_a_block, cudaMemcpyHostToDevice);

    cudaMalloc(&d_hashes[0], max_transactions_in_a_block * SHA256_HASH_SIZE);
    cudaMalloc(&d_hashes[1], max_transactions_in_a_block * SHA256_HASH_SIZE);

    int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    hash_transactions_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_transactions, transaction_size, d_hashes[current], n);
    // cudaDeviceSynchronize();

    while (num_hashes > 1) {
        if (num_hashes % 2 == 1) {
            cudaMemcpy(
                d_hashes[current] + num_hashes * SHA256_HASH_SIZE,
                d_hashes[current] + (num_hashes - 1) * SHA256_HASH_SIZE,
                SHA256_HASH_SIZE,
                cudaMemcpyDeviceToDevice
            );
            num_hashes++;
        }

        int pairs = num_hashes / 2;
        blocks = (pairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

        hash_pairs_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_hashes[current], d_hashes[1 - current], num_hashes);
        // cudaDeviceSynchronize();

        num_hashes = pairs;
        current = 1 - current;
    }

    cudaMemcpy(merkle_root, d_hashes[current], SHA256_HASH_SIZE, cudaMemcpyDeviceToHost);

    cudaFree(d_transactions);
    cudaFree(d_hashes[0]);
    cudaFree(d_hashes[1]);
    free(h_level);
}

// TODO 2: Implement this function in CUDA

int intToStringHost(uint32_t value, char* buffer) {
    return sprintf(buffer, "%u", value);
}

__global__ void find_nonce_kernel(BYTE* difficulty, uint32_t max_nonce, BYTE* block_content, size_t current_length,
                                  uint32_t* nonce_out) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_threads = gridDim.x * blockDim.x;

    char nonce_str[NONCE_SIZE];
    BYTE local_hash[SHA256_HASH_SIZE];
    BYTE local_input[BLOCK_SIZE];

    // d_strcpy
    for (size_t i = 0; i < current_length; ++i) {
        local_input[i] = block_content[i];
    }

    for (uint32_t nonce = tid; nonce < max_nonce; nonce += total_threads) {

        if (*nonce_out <= nonce) {
            break;
        }

        // IntToString
        uint32_t num = nonce;
        int len = 0;

        if (num == 0) {
            nonce_str[len++] = '0';
        } else {
            char rev[NONCE_SIZE];
            while (num != 0) {
                rev[len++] = '0' + (num % 10);
                num /= 10;
            }
            for (int i = 0; i < len; ++i) {
                nonce_str[i] = rev[len - i - 1];
            }
        }
        nonce_str[len] = '\0';

        // d_strcpy
        for (int i = 0; i < len; ++i) {
            local_input[current_length + i] = nonce_str[i];
        }
        local_input[current_length + len] = '\0';

        apply_sha256(local_input, local_hash);

        if (compare_hashes(local_hash, difficulty) <= 0) {
            atomicMin(nonce_out, nonce);
        }
    }
}
int find_nonce(BYTE *difficulty, uint32_t max_nonce, BYTE *block_content, size_t current_length,
               BYTE *block_hash, uint32_t *valid_nonce) {
    const int threads_per_block = 256;
    const int blocks = 64;

    BYTE *d_difficulty, *d_block_content;
    uint32_t *d_valid_nonce;

    cudaMalloc(&d_difficulty, SHA256_HASH_SIZE);
    cudaMalloc(&d_block_content, BLOCK_SIZE);
    cudaMalloc(&d_valid_nonce, sizeof(uint32_t));

    uint32_t max_val = 0xFFFFFFFF;
    cudaMemcpy(d_valid_nonce, &max_val, sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_difficulty, difficulty, SHA256_HASH_SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_block_content, block_content, current_length, cudaMemcpyHostToDevice);

    find_nonce_kernel<<<blocks, threads_per_block>>>(d_difficulty, max_nonce, d_block_content, current_length,
                                                     d_valid_nonce);

    cudaMemcpy(valid_nonce, d_valid_nonce, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_difficulty);
    cudaFree(d_block_content);
    cudaFree(d_valid_nonce);

    if (*valid_nonce == 0xFFFFFFFF) {
        return 1;
    }

    BYTE full_input[BLOCK_SIZE];
    memcpy(full_input, block_content, current_length);

    char nonce_str[NONCE_SIZE];
    int len = intToStringHost(*valid_nonce, nonce_str);
    memcpy(full_input + current_length, nonce_str, len);

    apply_sha256(full_input, block_hash);

    return 0;
}


__global__ void dummy_kernel() {}

// Warm-up function
void warm_up_gpu() {
    BYTE *dummy_data;
    cudaMalloc((void **)&dummy_data, 256);
    dummy_kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    cudaFree(dummy_data);
}
