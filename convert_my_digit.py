from PIL import Image, ImageOps
import numpy as np

# 1. 读取你自己拍的照片
image_path = "my_digit.jpg " 
try:
    img = Image.open(image_path).convert('L') # 转换为灰度图
except FileNotFoundError:
    print(f"找不到文件 {image_path}，请确认名字和路径对不对哦！")
    exit()

# 2. 图像预处理 (白纸黑字 -> 黑底白字，并缩放)
img = ImageOps.invert(img) # 反色：变成黑底白字
img = img.resize((28, 28), Image.Resampling.LANCZOS) # 强行缩放到 28x28 像素

# 3. 转换为与 PyTorch 相同的浮点数数组 (0.0 到 1.0 之间)
img_array = np.array(img, dtype=np.float32) / 255.0
flat_data = img_array.flatten()

# 4. 导出为 C 语言头文件
output_file = "my_test_image.h"
with open(output_file, "w") as f:
    f.write("#ifndef MY_TEST_IMAGE_H\n#define MY_TEST_IMAGE_H\n\n")
    f.write("// 这是你自己手写的数字图片！\n")
    f.write(f"const float my_image_data[{len(flat_data)}] = {{\n")
    
    for i, val in enumerate(flat_data):
        f.write(f"{val:.6f}f")
        if i < len(flat_data) - 1:
            f.write(", ")
        if (i + 1) % 10 == 0:
            f.write("\n")
            
    f.write("\n};\n\n#endif // MY_TEST_IMAGE_H\n")

print(f"太棒了！你的图片已成功转换为 C 语言数组，保存在 {output_file} 中。")