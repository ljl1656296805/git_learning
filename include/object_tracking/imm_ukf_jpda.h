#pragma once
#include <vector>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Dense>
#include "object_tracking/ukf.h"

// 生成“global”坐标原点点（用于可视化/TF），时间单位=秒
void getOriginPoints(double timestamp_sec,
                     std::vector<std::vector<double>>& originPoints,
                     double v_gps, double yaw_gps);

// IMM-UKF-JPDA 主入口
void immUkfJpdaf(std::vector<pcl::PointCloud<pcl::PointXYZ>> bBoxes,
                 double timestamp_sec,
                 pcl::PointCloud<pcl::PointXYZ>& targetPoints,
                 std::vector<std::vector<double>>& targetVandYaw,
                 std::vector<int>& trackManage,
                 std::vector<bool>& isStaticVec,
                 std::vector<bool>& isVisVec,
                 std::vector<pcl::PointCloud<pcl::PointXYZ>>& visBBs);
