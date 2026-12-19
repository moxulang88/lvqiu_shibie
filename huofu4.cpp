#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

int main()
{
    std::string img_path = "src/4.jpg";
    cv::Mat img = cv::imread(img_path);

    if (img.empty())
    {
        std::cout << "读取失败：" << img_path << std::endl;
        return -1;
    }

    // ========== HSV：适配图里淡黄绿色小球 ==========
    cv::Scalar lower_green_yellow(20, 40, 70);
    cv::Scalar upper_green_yellow(65, 180, 250);

    cv::Mat hsv, mask;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, lower_green_yellow, upper_green_yellow, mask);
    cv::medianBlur(mask, mask, 3);

    // 自适应面积阈值
    double k = std::min(img.cols, img.rows) / 480.0;
    double k2 = k * k;

    const double SINGLE_AREA_MIN = 60.0 * k2;
    const double SINGLE_AREA_MAX = 900.0 * k2;
    const double MERGE_AREA_MAX  = 1800.0 * k2;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Vec3f> balls;

    // ROI：适配这张图小球聚集的中间区域
    double roi_x1 = 0.15;
    double roi_y1 = 0.20;
    double roi_x2 = 0.75;
    double roi_y2 = 0.85;

    for (size_t i = 0; i < contours.size(); i++)
    {
        double area = cv::contourArea(contours[i]);
        cv::Rect rect = cv::boundingRect(contours[i]);

        if (rect.height == 0) continue;

        double cx = rect.x + rect.width / 2.0;
        double cy = rect.y + rect.height / 2.0;
        if (cx < mask.cols * roi_x1 || cx > mask.cols * roi_x2 ||
            cy < mask.rows * roi_y1 || cy > mask.rows * roi_y2)
            continue;

        double aspect_ratio = (double)rect.width / rect.height;
        double perimeter = cv::arcLength(contours[i], true);
        double roundness = (perimeter > 1e-6)
                               ? (4 * CV_PI * area / (perimeter * perimeter))
                               : 0.0;

        if (area < SINGLE_AREA_MIN || area > MERGE_AREA_MAX)
            continue;

        // 单球判断
        if (area <= SINGLE_AREA_MAX)
        {
            if (aspect_ratio < 0.60 || aspect_ratio > 1.55)
                continue;
            if (roundness < 0.55)
                continue;

            cv::Point2f center;
            float radius;
            cv::minEnclosingCircle(contours[i], center, radius);
            balls.push_back(cv::Vec3f(center.x, center.y, radius));
        }
        // 粘连球拆分
        else
        {
            cv::Rect roi_rect = rect;
            cv::Mat roi_mask = cv::Mat::zeros(roi_rect.size(), CV_8UC1);
            cv::drawContours(roi_mask, contours, (int)i, cv::Scalar(255), cv::FILLED);

            cv::Mat dist;
            cv::distanceTransform(roi_mask, dist, cv::DIST_L2, 5);

            double minVal, maxVal;
            cv::minMaxLoc(dist, &minVal, &maxVal);
            if (maxVal < 4.0) continue;

            cv::Mat dilated;
            cv::dilate(dist, dilated, cv::Mat(), cv::Point(-1, -1), 2);
            cv::Mat local_max = (dist >= dilated - 1e-4) & (dist > maxVal * 0.32);
            cv::Mat local_u8;
            local_max.convertTo(local_u8, CV_8U, 255);

            std::vector<std::vector<cv::Point>> peak_contours;
            cv::findContours(local_u8, peak_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            std::vector<cv::Point2f> local_centers;
            for (const auto& pc : peak_contours)
            {
                cv::Moments m = cv::moments(pc);
                if (m.m00 < 1e-6) continue;

                int lx = cvRound(m.m10 / m.m00);
                int ly = cvRound(m.m01 / m.m00);
                if (lx < 0 || lx >= dist.cols || ly < 0 || ly >= dist.rows)
                    continue;

                float r = dist.at<float>(ly, lx);
                float minR = 3.0f * (float)k;
                float maxR = 26.0f * (float)k;
                if (r < minR || r > maxR) continue;

                bool dup = false;
                for (auto& c : local_centers)
                {
                    if (std::hypot(c.x - (lx + roi_rect.x), c.y - (ly + roi_rect.y)) < r * 0.65f)
                    {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;

                local_centers.emplace_back((float)(lx + roi_rect.x), (float)(ly + roi_rect.y));
                balls.push_back(cv::Vec3f((float)(lx + roi_rect.x),
                                          (float)(ly + roi_rect.y),
                                          r));
            }
        }
    }

    // 输出：黑白mask + 红圈
    cv::Mat result_img;
    cv::cvtColor(mask, result_img, cv::COLOR_GRAY2BGR);

    for (size_t i = 0; i < balls.size(); i++)
    {
        cv::Point center(cvRound(balls[i][0]), cvRound(balls[i][1]));
        int radius = cvRound(balls[i][2]);
        cv::circle(result_img, center, radius, cv::Scalar(0, 0, 255), 2);
    }

    std::string save_path = "hh1/4_result.jpg";
    cv::imwrite(save_path, result_img);

    std::cout << "图片4完成" << std::endl;

    return 0;
}
