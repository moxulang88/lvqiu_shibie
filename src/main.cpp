#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

int main()
{
    // 设置绿色HSV阈值
    cv::Scalar lower_green = cv::Scalar(25,29,29);
    cv::Scalar upper_green = cv::Scalar(100, 255, 255);

    for (int i = 1; i <= 5; i++)
    {
        std::string img_name = std::to_string(i) + ".jpg";
        cv::Mat img = cv::imread(img_name);

        // 读失败就跳过
        if (img.empty())
        {
            std::cout << "[失败] " << img_name << " 读取失败，已跳过" << std::endl;
            continue;
        }

        cv::Mat hsv, mask;
        // 转HSV颜色空间
        cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
        // 按阈值抠出绿色区域,用白色表示绿色，其余为黑色
        cv::inRange(hsv, lower_green, upper_green, mask);
        // 中值滤波去下小噪点，边缘不糊
        cv::medianBlur(mask, mask, 3);
        // 保存分割后的黑白图到result文件夹
        std::string result_name = "result/" + std::to_string(i) + "_result.jpg";
        cv::imwrite(result_name, mask);
        std::cout << img_name << " 颜色分割完成" << std::endl;
    }

    std::cout << "\n全部图片处理结束" << std::endl;
    return 0;
}
