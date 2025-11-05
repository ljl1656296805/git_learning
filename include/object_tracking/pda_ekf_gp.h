

#ifndef OBJECT_TRACKING_PDA_EKF_GP_H
#define OBJECT_TRACKING_PDA_EKF_GP_H

#include <vector>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

/**
 * @brief 最近邻 + EKF 扩展目标跟踪（EOT）主函数
 *
 * 输入：
 *   - bBoxes：每个聚类对应的 3D 包围框（底面4点即可）
 *   - clusterClouds：每个目标对应的聚类点云（可为空）
 *   - timestamp：时间戳（秒）
 *
 * 输出：
 *   - targetPoints：当前所有目标的中心点 (x,y)
 *   - targetVandYaw：每个目标的速度与航向角 [v, yaw]
 *   - trackManage：Track 状态（1/2/3建立，5稳定，>5衰减）
 *   - isStaticVec：是否静止目标
 *   - isVisVec：是否可视化输出（即是否有框）
 *   - visBBs：用于可视化的底面矩形框点云
 *
 * 注意：
 *   - 内部维护全局 Track 容器（即不需要外部缓存状态）
 *   - 每帧调用一次即可
 */
void EkfPdaEOT(
  const std::vector<pcl::PointCloud<pcl::PointXYZ>>& bBoxes,
  const std::vector<pcl::PointCloud<pcl::PointXYZ>>& clusterClouds,
  double timestamp,
  pcl::PointCloud<pcl::PointXYZ>& targetPoints,
  std::vector<std::vector<double>>& targetVandYaw,
  std::vector<int>& trackManage,
  std::vector<bool>& isStaticVec,
  std::vector<bool>& isVisVec,
  std::vector<pcl::PointCloud<pcl::PointXYZ>>& visBBs
);

#endif // OBJECT_TRACKING_PDA_EKF_GP_H
