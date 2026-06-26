% =========================================================================
% 本地带噪图片：小波变换去噪及前后对比完整代码
% =========================================================================
clear; clc; close all;

%% 1. 加载你手上的带噪数字图片

image_path = 'D:\yanjiusheng\VS code\ZYNQ_CNN_Python\my_digit.jpg'; 

if ~exist(image_path, 'file')
    error('【错误】找不到图片，请检查路径是否正确！\n当前路径：%s', image_path);
end

% 读取图片
img_raw = imread(image_path);

% 预处理：如果是彩色图，先转为单通道灰度图；然后转为双精度浮点数
if size(img_raw, 3) == 3
    img_noisy = rgb2gray(img_raw);
else
    img_noisy = img_raw;
end
img_noisy = im2double(img_noisy); % 归一化到 [0, 1] 之间，方便数学运算

%% 2. 执行二维离散小波变换 (DWT) 去噪
% --- 小波参数配置 (你可以根据实际去噪效果微调这俩参数) ---
wavelet_basis = 'sym4';  % 小波基类型：推荐使用 'sym4' (对称性好) 或 'db4' (边缘平滑)
decomp_level = 2;        % 分解层数：通常数字图片 2~4 层效果最好

% 自动计算全局去噪阈值 (thr)、软/硬阈值选择 (sorh)、以及是否保留低频近似系数 (keepapp)
[thr, sorh, keepapp] = ddencmp('den', 'wv', img_noisy);

% 核心处理：执行小波分解、阈值截断、并重构还原图像
img_denoised = wdencmp('gbl', img_noisy, wavelet_basis, decomp_level, thr, sorh, keepapp);

%% 3. 生成高清处理前后对比图
figure('Name', '小波变换去噪前后对比', 'Position', [200, 200, 900, 450]);

% --- 绘制左图：你的原始带噪图像 ---
subplot(1, 2, 1);
imshow(img_noisy);
title('处理前：原始带噪声的数字图片', 'FontWeight', 'bold', 'FontSize', 12);
% 添加坐标轴刻度让汇报截图看起来更严谨
axis on; 

% --- 绘制右图：小波去噪后的图像 ---
subplot(1, 2, 2);
imshow(img_denoised);
title(sprintf('处理后：小波去噪结果 (小波基: %s, 层数: %d)', wavelet_basis, decomp_level), 'FontWeight', 'bold', 'FontSize', 12);
axis on;

% 添加主标题
sgtitle('基于二维离散小波变换的数字图像去噪验证', 'FontSize', 15, 'FontWeight', 'bold');