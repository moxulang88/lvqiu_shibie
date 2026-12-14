#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

int main()
{
    for (int i = 1; i <= 5; i++)
    {
        std::string img_name = std::to_string(i) + ".jpg";
        cv::Mat img = cv::imread(img_name);

        if (img.empty())
        {
            std::cout << "[警告] 读取 " << img_name << " 失败，已跳过" << std::endl;
            continue;
        }

        std::string result_name = "result/" + std::to_string(i) + "_result.jpg";
        cv::imwrite(result_name, img);

        std::cout << "[完成] 已保存：" << result_name << std::endl;
    }

    std::cout << "\n全部5张图片处理完毕！" << std::endl;
    return 0;
}
