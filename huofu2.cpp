#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

int main()
{
    std::string img_path = "src/2.jpg";
    cv::Mat img = cv::imread(img_path);

    if (img.empty())
    {
        std::cout << "读取失败：" << img_path << std::endl;
        return -1;
    }

    // 1. HSV分割
    cv::Scalar lower_green = cv::Scalar(28, 45, 40);
    cv::Scalar upper_green = cv::Scalar(92, 255, 255);

    cv::Mat hsv, mask;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, lower_green, upper_green, mask);
    cv::medianBlur(mask, mask, 5);

    // 霍夫圆
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(
        mask,
        circles,
        cv::HOUGH_GRADIENT,
        1.0,
        27,     
        80,
        12,    
        20,
        40
    );

    if (circles.empty())
    {
        std::cout << "霍夫圆未检测到任何目标" << std::endl;
        return 0;
    }

    cv::Mat dist;
    cv::distanceTransform(mask, dist, cv::DIST_L2, 5);

    std::vector<cv::Vec3f> refined_circles;

    for (size_t i = 0; i < circles.size(); i++)
    {
        int x = cvRound(circles[i][0]);
        int y = cvRound(circles[i][1]);

        int search_radius = 30;
        int x1 = std::max(0, x - search_radius);
        int y1 = std::max(0, y - search_radius);
        int x2 = std::min(mask.cols - 1, x + search_radius);
        int y2 = std::min(mask.rows - 1, y + search_radius);

        cv::Rect roi(x1, y1, x2 - x1 + 1, y2 - y1 + 1);
        cv::Mat dist_roi = dist(roi);

        double max_val = 0;
        cv::Point max_loc;
        cv::minMaxLoc(dist_roi, nullptr, &max_val, nullptr, &max_loc);

        cv::Point refined_center(x1 + max_loc.x, y1 + max_loc.y);
        float refined_radius = static_cast<float>(max_val) - 2.0f;

        refined_circles.push_back(
            cv::Vec3f(
                static_cast<float>(refined_center.x),
                static_cast<float>(refined_center.y),
                refined_radius
            )
        );
    }

    // 4. 画圈
    cv::Mat result_img;
    cv::cvtColor(mask, result_img, cv::COLOR_GRAY2BGR);

    for (size_t i = 0; i < refined_circles.size(); i++)
    {
        cv::Point center(
            cvRound(refined_circles[i][0]),
            cvRound(refined_circles[i][1])
        );
        int radius = cvRound(refined_circles[i][2]);
        cv::circle(result_img, center, radius, cv::Scalar(0, 0, 255), 2);
    }

    // 5. 保存结果
    std::string save_path = "hh1/2_result.jpg";
    cv::imwrite(save_path, result_img);
    std::cout << "图片2完成：" <<std::endl;

    return 0;
}
