#include <stdio.h>
#include <math.h>
#include "platform.h"
#include "xil_printf.h"
#include "sleep.h"

// 【三大核心专属库】
#include "xil_cache.h"     // 处理 Cache 一致性
#include "xparameters.h"   // 硬件外设地址映射表
#include "xconv_core.h"    // FPGA 加速器专属驱动

// 引入权重和测试图片
#include "cnn_weights.h"
#include "my_test_image.h"

// 实例化 FPGA 卷积加速器
XConv_core HlsConv;

// ==========================================
// 全局变量区：必须放在全局以保证内存在 DDR 中分配连续空间
// ==========================================
float hw_conv_output[2704];    // 接收 FPGA 算完吐出来的结果
float clean_image_data[784];   // 存放 ARM 端小波去噪后的干净图像数据

// ==========================================
// ARM 负责前端预处理：二维离散小波去噪 (2D-DWT & IDWT)
// ==========================================
void wavelet_denoise_2d(const float input_image[784], float output_image[784], float threshold) {
    float temp[28][28];
    float ll[14][14], hl[14][14], lh[14][14], hh[14][14];
    const float inv_sqrt2 = 0.70710678f; // 1/√2

    // 1. 分解：一维行变换
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 14; c++) {
            float even = input_image[r * 28 + 2 * c];
            float odd  = input_image[r * 28 + 2 * c + 1];
            temp[r][c]      = (even + odd) * inv_sqrt2;
            temp[r][c + 14] = (even - odd) * inv_sqrt2;
        }
    }

    // 2. 分解：一维列变换
    for (int c = 0; c < 28; c++) {
        for (int r = 0; r < 14; r++) {
            float even = temp[2 * r][c];
            float odd  = temp[2 * r + 1][c];
            float low  = (even + odd) * inv_sqrt2;
            float high = (even - odd) * inv_sqrt2;

            if (c < 14) {
                ll[r][c] = low;   // LL: 近似分量
                lh[r][c] = high;  // LH: 垂直细节
            } else {
                hl[r][c - 14] = low;   // HL: 水平细节
                hh[r][c - 14] = high;  // HH: 对角线细节
            }
        }
    }

    // 3. 软阈值处理 - 抑制高频噪声分量
    for(int r = 0; r < 14; r++) {
        for(int c = 0; c < 14; c++) {
            // 处理 HL
            if (hl[r][c] > threshold) hl[r][c] -= threshold;
            else if (hl[r][c] < -threshold) hl[r][c] += threshold;
            else hl[r][c] = 0.0f;

            // 处理 LH
            if (lh[r][c] > threshold) lh[r][c] -= threshold;
            else if (lh[r][c] < -threshold) lh[r][c] += threshold;
            else lh[r][c] = 0.0f;

            // 处理 HH
            if (hh[r][c] > threshold) hh[r][c] -= threshold;
            else if (hh[r][c] < -threshold) hh[r][c] += threshold;
            else hh[r][c] = 0.0f;
        }
    }

    // 4. 重构：逆一维列变换
    for(int c = 0; c < 14; c++) {
        for(int r = 0; r < 14; r++) {
            temp[2*r][c]   = (ll[r][c] + lh[r][c]) * inv_sqrt2;
            temp[2*r+1][c] = (ll[r][c] - lh[r][c]) * inv_sqrt2;
            temp[2*r][c+14]   = (hl[r][c] + hh[r][c]) * inv_sqrt2;
            temp[2*r+1][c+14] = (hl[r][c] - hh[r][c]) * inv_sqrt2;
        }
    }

    // 5. 重构：逆一维行变换
    for(int r = 0; r < 28; r++) {
        for(int c = 0; c < 14; c++) {
            float low  = temp[r][c];
            float high = temp[r][c+14];
            output_image[r * 28 + 2 * c]     = (low + high) * inv_sqrt2;
            output_image[r * 28 + 2 * c + 1] = (low - high) * inv_sqrt2;
        }
    }
}

// ==========================================
// ARM 负责后端推理：池化层和全连接层 (纯软件)
// ==========================================
void maxpool2d(float in[4][26][26], float out[4][13][13]) {
    for (int c = 0; c < 4; c++) {
        for (int y = 0; y < 13; y++) {
            for (int x = 0; x < 13; x++) {
                float max_val = in[c][y*2][x*2];
                if (in[c][y*2+1][x*2] > max_val)   max_val = in[c][y*2+1][x*2];
                if (in[c][y*2][x*2+1] > max_val)   max_val = in[c][y*2][x*2+1];
                if (in[c][y*2+1][x*2+1] > max_val) max_val = in[c][y*2+1][x*2+1];
                out[c][y][x] = max_val;
            }
        }
    }
}

void fc_layer(float in[4][13][13], float out[10]) {
    for (int i = 0; i < 10; i++) {
        float sum = fc_bias[i];
        for (int j = 0; j < 676; j++) {
            int c = j / 169;
            int rem = j % 169;
            int y = rem / 13;
            int x = rem % 13;
            sum += in[c][y][x] * fc_weight[i * 676 + j];
        }
        out[i] = sum;
    }
}

// ==========================================
// 提取出一个公共推理函数，方便在实验 A 和 B 中复用
// ==========================================
int run_cnn_inference(const float* input_image_ptr) {
    // 1. 传递物理地址给 FPGA
    XConv_core_Set_image_r(&HlsConv, (u64)(u32)input_image_ptr);
    XConv_core_Set_weights(&HlsConv, (u64)(u32)conv1_weight);
    XConv_core_Set_bias(&HlsConv, (u64)(u32)conv1_bias);
    XConv_core_Set_output_r(&HlsConv, (u64)(u32)hw_conv_output);

    // 2. 强制刷新 Cache (将当前的图像和权重刷入 DDR3)
    Xil_DCacheFlushRange((INTPTR)input_image_ptr, 784 * sizeof(float));
    Xil_DCacheFlushRange((INTPTR)conv1_weight, 36 * sizeof(float));
    Xil_DCacheFlushRange((INTPTR)conv1_bias, 4 * sizeof(float));

    // 3. 启动 FPGA 并等待完成
    XConv_core_Start(&HlsConv);
    while(!XConv_core_IsDone(&HlsConv));

    // 4. 强制失效 Cache (准备让 ARM 读取 FPGA 写回的最新结果)
    Xil_DCacheInvalidateRange((INTPTR)hw_conv_output, 2704 * sizeof(float));

    // 5. ARM 接手池化与全连接
    float pool_out[4][13][13] = {0};
    float fc_out[10] = {0};
    maxpool2d((float (*)[26][26])hw_conv_output, pool_out);
    fc_layer(pool_out, fc_out);

    // 6. 找出最高得分并返回预测值
    int prediction = 0;
    float max_score = fc_out[0];
    for (int i = 1; i < 10; i++) {
        if (fc_out[i] > max_score) {
            max_score = fc_out[i];
            prediction = i;
        }
    }
    return prediction;
}

// ==========================================
// 主函数：执行双输出对比实验
// ==========================================
int main() {
    init_platform();

    print("\n\r==================================================\n\r");
    print(" ZYNQ HW/SW Co-Design: Comparative Experiment\n\r");
    print("==================================================\n\r");

    // 全局初始化 FPGA (整个系统生命周期只需初始化一次)
    print("Initializing FPGA IP...\n\r");
    XConv_core_Initialize(&HlsConv, XPAR_CONV_CORE_0_DEVICE_ID);

    // --------------------------------------------------
    // 实验组 A：不使用小波去噪（直接送入原图）
    // --------------------------------------------------
    print("\n\r[Test A] Running CNN with NOISY image (No Wavelet)...\n\r");
    int pred_noisy = run_cnn_inference(my_image_data);
    printf("  >>> Result A (No Denoising) : %d \n\r", pred_noisy);

    // --------------------------------------------------
    // 实验组 B：使用小波去噪预处理后再推断
    // --------------------------------------------------
    print("\n\r[Test B] Running Wavelet Denoising Preprocessing...\n\r");

    // 设置去噪阈值 (如果图片噪点很大，可以适当调高这个值)
    float wavelet_threshold = 0.1f;
    wavelet_denoise_2d(my_image_data, clean_image_data, wavelet_threshold);
    print("         Denoising Complete! Now running CNN...\n\r");

    int pred_clean = run_cnn_inference(clean_image_data);
    printf("  >>> Result B (With Wavelet) : %d \n\r", pred_clean);

    // --------------------------------------------------
    // 打印最终结论
    // --------------------------------------------------
    print("\n\r==================================================\n\r");
    if (pred_noisy != pred_clean) {
        print(" Conclusion: Wavelet Denoising corrected the prediction!\n\r");
    } else {
        print(" Conclusion: Prediction remained stable in both tests.\n\r");
    }
    print("==================================================\n\r");

    cleanup_platform();
    return 0;
}
