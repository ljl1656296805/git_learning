#include <ros/ros.h>
#include <visualization_msgs/Marker.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <tf/transform_datatypes.h>

#include <iomanip>
#include <algorithm>
#include <cmath>

#include "object_tracking_msgs/trackbox.h"
#if 0
#include "object_tracking/imm_ukf_jpda.h"
#include "object_tracking/pda_ekf_gp.h"
#endif
#include "object_tracking/pda_ekf_gp_tracker.h"

using namespace std;
using namespace pcl;

static ros::Publisher vis_pub;
static int frame_count = 0;

// 可视化坐标系与Z高度
static const char* kVizFrame = "livox_frame";
static constexpr double kVizZ = -1.73 / 2.0;

static inline bool finite_val(double v) {
  return std::isfinite(v) && std::abs(v) < 1e6;
}

// /track_box 回调：主流程
void track_cb(const object_tracking_msgs::trackbox& input)
{
  const ros::Time ts = input.header.stamp;
  const double timestamp = ts.toSec();

  ROS_INFO_STREAM(std::fixed << std::setprecision(9)
      << "input stamp.toSec=" << ts.toSec()
      << "  sec=" << ts.sec
      << "  nsec=" << std::setw(9) << std::setfill('0') << ts.nsec);

  frame_count++;
  ROS_INFO_STREAM("Frame " << frame_count);

  const int box_num = static_cast<int>(input.box_num);
  std::vector<PointCloud<PointXYZ>> bBoxes;
  bBoxes.reserve(box_num);
  std::vector<PointCloud<PointXYZ>> clusterClouds;
  clusterClouds.reserve(box_num);

  int offset = 0;
  for (int i = 0; i < box_num; ++i) {
    if (i >= static_cast<int>(input.x1.size())) break;

    PointCloud<PointXYZ> one; one.header.frame_id = kVizFrame;
    one.points.reserve(4);
    auto push_xy = [&](double x, double y) {
      if (!finite_val(x) || !finite_val(y)) return;
      PointXYZ p; p.x = x; p.y = y; p.z = kVizZ;
      one.push_back(p);
    };
    push_xy(input.x1[i], input.y1[i]);
    push_xy(input.x2[i], input.y2[i]);
    push_xy(input.x3[i], input.y3[i]);
    push_xy(input.x4[i], input.y4[i]);
    if (one.size() == 4) bBoxes.push_back(std::move(one));

    int count = input.cluster_counts[i];
    PointCloud<PointXYZ> cluster;
    cluster.points.reserve(count);
    for (int j = 0; j < count; ++j) {
      if (offset + j >= input.cluster_points.size()) break;
      geometry_msgs::Point32 pt = input.cluster_points[offset + j];
      cluster.push_back(PointXYZ(pt.x, pt.y, pt.z));
    }
    offset += count;
    clusterClouds.push_back(std::move(cluster));
  }

  // === 调用 PDA-EKF-GP 跟踪 ===
  PointCloud<PointXYZ> targetPoints;
  vector<vector<double>> targetVandYaw;  // [v, yaw, l, w]
  vector<int> trackManage;
  vector<bool> isStaticVec;
  vector<bool> isVisVec;
  vector<PointCloud<PointXYZ>> visBBs;

  // * 传入框和对应的点云
  EkfPdaEOT(bBoxes, clusterClouds, timestamp,
            targetPoints, targetVandYaw,
            trackManage, isStaticVec, isVisVec, visBBs);

  // === 长度对齐 ===
  const size_t N = std::min({
      targetPoints.size(),
      targetVandYaw.size(),
      trackManage.size(),
      isStaticVec.size(),
      isVisVec.size()
  });

  if (N == 0) {
    ROS_WARN_THROTTLE(1.0, "[obj_track] empty outputs: pts=%zu vy=%zu mg=%zu st=%zu vis=%zu",
                      targetPoints.size(), targetVandYaw.size(),
                      trackManage.size(), isStaticVec.size(), isVisVec.size());
    return;
  }

  // === 可视化：运动箭头 ===
  int drawn_arrows = 0;
  for (size_t i = 0; i < N; ++i) {
    if (trackManage[i] == 0 || !isVisVec[i] || isStaticVec[i]) continue;

    double tv = targetVandYaw[i].size() >= 1 ? targetVandYaw[i][0] : 0.0;
    double tyaw = targetVandYaw[i].size() >= 2 ? targetVandYaw[i][1] : 0.0;
    if (!finite_val(tv) || !finite_val(tyaw)) continue;

    visualization_msgs::Marker arrow;
    arrow.header.frame_id = kVizFrame;
    arrow.header.stamp = ts;
    arrow.ns = "arrows";
    arrow.id = static_cast<int>(i);
    arrow.type = visualization_msgs::Marker::ARROW;
    arrow.action = visualization_msgs::Marker::ADD;
    arrow.lifetime = ros::Duration(0.2);
    arrow.color.g = 1.0f;
    arrow.color.a = 1.0f;
    arrow.pose.position.x = targetPoints[i].x;
    arrow.pose.position.y = targetPoints[i].y;
    arrow.pose.position.z = kVizZ;
    tf::Quaternion q = tf::createQuaternionFromYaw(tyaw);
    arrow.pose.orientation.x = q.getX();
    arrow.pose.orientation.y = q.getY();
    arrow.pose.orientation.z = q.getZ();
    arrow.pose.orientation.w = q.getW();
    arrow.scale.x = std::max(0.05, std::min(tv, 30.0));
    arrow.scale.y = 0.12;
    arrow.scale.z = 0.12;
    vis_pub.publish(arrow);
    ++drawn_arrows;
  }

  // === 可视化：外形矩形 ===
  for (size_t i = 0; i < N; ++i) {
    if (trackManage[i] == 0 || !isVisVec[i]) continue;
    double cx = targetPoints[i].x, cy = targetPoints[i].y;
    double yaw = targetVandYaw[i].size() >= 2 ? targetVandYaw[i][1] : 0.0;
    double len = targetVandYaw[i].size() >= 3 ? targetVandYaw[i][2] : 2.0;
    double wid = targetVandYaw[i].size() >= 4 ? targetVandYaw[i][3] : 1.0;
    double c = cos(yaw), s = sin(yaw);

    std::vector<Eigen::Vector2d> corners = {
      {+len/2, +wid/2},
      {+len/2, -wid/2},
      {-len/2, -wid/2},
      {-len/2, +wid/2},
      {+len/2, +wid/2}
    };

    visualization_msgs::Marker box;
    box.header.frame_id = kVizFrame;
    box.header.stamp = ts;
    box.ns = "tracked_box";
    box.id = static_cast<int>(1000 + i);
    box.type = visualization_msgs::Marker::LINE_STRIP;
    box.action = visualization_msgs::Marker::ADD;
    box.lifetime = ros::Duration(0.2);
    box.scale.x = 0.05;

    if (isStaticVec[i]) { box.color.b = 1.0; box.color.a = 1.0; }
    else if (trackManage[i] < 5) { box.color.r = 1.0; box.color.g = 1.0; box.color.a = 1.0; }
    else if (trackManage[i] == 5) { box.color.g = 1.0; box.color.a = 1.0; }
    else { box.color.r = 1.0; box.color.a = 1.0; }

    for (auto &pt : corners) {
      geometry_msgs::Point p;
      p.x = cx + c * pt.x() - s * pt.y();
      p.y = cy + s * pt.x() + c * pt.y();
      p.z = kVizZ;
      box.points.push_back(p);
    }
    vis_pub.publish(box);

    visualization_msgs::Marker head;
    head.header = box.header;
    head.ns = "box_head";
    head.id = static_cast<int>(2000 + i);
    head.type = visualization_msgs::Marker::ARROW;
    head.action = visualization_msgs::Marker::ADD;
    head.lifetime = ros::Duration(0.2);
    head.scale.x = len * 0.6;
    head.scale.y = 0.1;
    head.scale.z = 0.1;
    head.color = box.color;
    head.pose.position.x = cx;
    head.pose.position.y = cy;
    head.pose.position.z = kVizZ;
    tf::Quaternion qh = tf::createQuaternionFromYaw(yaw);
    head.pose.orientation.x = qh.getX();
    head.pose.orientation.y = qh.getY();
    head.pose.orientation.z = qh.getZ();
    head.pose.orientation.w = qh.getW();
    vis_pub.publish(head);
  }

  // === 彩点显示（状态） ===
  visualization_msgs::Marker pointsY, pointsG, pointsR, pointsB;
  pointsY.header.frame_id = pointsG.header.frame_id =
  pointsR.header.frame_id = pointsB.header.frame_id = kVizFrame;

  pointsY.header.stamp = pointsG.header.stamp =
  pointsR.header.stamp = pointsB.header.stamp = ts;
  pointsY.ns = pointsG.ns = pointsR.ns = pointsB.ns = "points";
  pointsY.action = pointsG.action = pointsR.action = pointsB.action =
      visualization_msgs::Marker::ADD;
  pointsY.pose.orientation.w = pointsG.pose.orientation.w =
  pointsR.pose.orientation.w = pointsB.pose.orientation.w = 1.0;
  pointsY.id = 1; pointsG.id = 2; pointsR.id = 3; pointsB.id = 4;
  pointsY.type = pointsG.type = pointsR.type = pointsB.type =
      visualization_msgs::Marker::POINTS;
  pointsY.scale.x = pointsG.scale.x = pointsR.scale.x = pointsB.scale.x = 0.5;
  pointsY.scale.y = pointsG.scale.y = pointsR.scale.y = pointsB.scale.y = 0.5;
  pointsY.color.r = 1.0f; pointsY.color.g = 1.0f; pointsY.color.b = 0.0f; pointsY.color.a = 1.0f;
  pointsG.color.g = 1.0f; pointsG.color.a = 1.0f;
  pointsR.color.r = 1.0f; pointsR.color.a = 1.0f;
  pointsB.color.b = 1.0f; pointsB.color.a = 1.0f;
  pointsY.lifetime = pointsG.lifetime = pointsR.lifetime = pointsB.lifetime = ros::Duration(0.2);

  for (size_t i = 0; i < N; ++i) {
    if (trackManage[i] == 0) continue;
    geometry_msgs::Point p; p.x = targetPoints[i].x; p.y = targetPoints[i].y; p.z = kVizZ;
    if (!finite_val(p.x) || !finite_val(p.y)) continue;
    if (isStaticVec[i]) pointsB.points.push_back(p);
    else if (trackManage[i] < 5) pointsY.points.push_back(p);
    else if (trackManage[i] == 5) pointsG.points.push_back(p);
    else pointsR.points.push_back(p);
  }

  vis_pub.publish(pointsY);
  vis_pub.publish(pointsG);
  vis_pub.publish(pointsR);
  vis_pub.publish(pointsB);

  ROS_INFO_THROTTLE(1.0,
    "[obj_track] t=%.6f boxes=%d targets=%zu drawn_arrows=%d "
    "pts Y/G/R/B = %zu/%zu/%zu/%zu",
    timestamp, box_num, targetPoints.size(), drawn_arrows,
    pointsY.points.size(), pointsG.points.size(),
    pointsR.points.size(), pointsB.points.size());
}

int main(int argc, char** argv)
{
  ros::init(argc, argv, "obj_track");
  ros::NodeHandle nh;
  ros::Subscriber sub_track = nh.subscribe("track_box", 10, track_cb);
  vis_pub = nh.advertise<visualization_msgs::Marker>("visualization_marker", 10);
  ros::spin();
  return 0;
}


#if 0
#include <ros/ros.h>
#include <visualization_msgs/Marker.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <tf/transform_datatypes.h>

#include <iomanip>
#include <algorithm>
#include <cmath>

#include "object_tracking_msgs/trackbox.h"
#include "object_tracking/imm_ukf_jpda.h"

#include "object_tracking/pda_ekf_gp.h"


// #include "object_tracking/imm_gpukf_tracker.h"   // ✅ 替换旧 imm_ukf_jpda.h

using namespace std;
using namespace pcl;

static ros::Publisher vis_pub;
static int frame_count = 0;

// 统一的可视化坐标系与 Z 放置高度（根据实际雷达安装高度调整）
static const char* kVizFrame = "livox_frame";
static constexpr double kVizZ = -1.73 / 2.0;  // 也可以改为 0.0

// 便捷的有限数判断
static inline bool finite_val(double v) {
  return std::isfinite(v) && std::abs(v) < 1e6;
}

// TODO : 分割trackbox中的点云数据并在immUkfJpdaf中添加额外点云向量输入

// /track_box 回调：主流程（输入即为 livox_frame 下的底面 4 点）
void track_cb (const object_tracking_msgs::trackbox& input)
{
  // === 时间戳（重要）：用消息自带 header.stamp，而非 now() ===
  const ros::Time ts = input.header.stamp;
  const double timestamp = ts.toSec();

  ROS_INFO_STREAM(std::fixed << std::setprecision(9)
      << "input stamp.toSec=" << ts.toSec()
      << "  sec=" << ts.sec
      << "  nsec=" << std::setw(9) << std::setfill('0') << ts.nsec);

  frame_count++;
  ROS_INFO_STREAM("Frame " << frame_count);

  // === 组装 bBoxes：每个 bbox 仅包含底面 4 点（z 统一放置到 kVizZ）===

  // TODO ： 不止步要传入bbox还要传入对应的点云
  // TODO ： bbox框主要用于数据关联，点云用来做扩展目标跟踪

  const int box_num = static_cast<int>(input.box_num);
  std::vector<PointCloud<PointXYZ>> bBoxes;
  bBoxes.reserve(box_num);

  // ! 新增的点云向量
  // === 新增：提取每个box对应的聚类点云 ===
  std::vector<PointCloud<PointXYZ>> clusterClouds;
  clusterClouds.reserve(box_num);

  int offset = 0;
  for (int i = 0; i < box_num; ++i) {
    // 越界保护（消息数组长度应 >= box_num）
    if (i >= static_cast<int>(input.x1.size()) ||
        i >= static_cast<int>(input.x2.size()) ||
        i >= static_cast<int>(input.x3.size()) ||
        i >= static_cast<int>(input.x4.size()) ||
        i >= static_cast<int>(input.y1.size()) ||
        i >= static_cast<int>(input.y2.size()) ||
        i >= static_cast<int>(input.y3.size()) ||
        i >= static_cast<int>(input.y4.size())) {
      ROS_WARN_THROTTLE(1.0, "[obj_track] trackbox arrays shorter than box_num, i=%d box_num=%d", i, box_num);
      break;
    }

    PointCloud<PointXYZ> one; one.header.frame_id = kVizFrame;
    one.points.reserve(4);

    auto push_xy = [&](double x, double y) {
      if (!finite_val(x) || !finite_val(y)) return;  // 跳过异常值
      PointXYZ p; p.x = x; p.y = y; p.z = kVizZ;
      one.push_back(p);
    };

    // 发布端约定：box[0..3] 的 x/y 分别填到 x1..x4 / y1..y4
    push_xy(input.x1[i], input.y1[i]);
    push_xy(input.x2[i], input.y2[i]);
    push_xy(input.x3[i], input.y3[i]);
    push_xy(input.x4[i], input.y4[i]);

    if (one.size() == 4) bBoxes.push_back(std::move(one));

    // ! 扩展的部分，各个框对应的点云
    int count = input.cluster_counts[i];
    PointCloud<PointXYZ> cluster;
    cluster.points.reserve(count);

    for (int j = 0; j < count; ++j) {
        if (offset + j >= input.cluster_points.size()) break;
        geometry_msgs::Point32 pt = input.cluster_points[offset + j];
        cluster.push_back(PointXYZ(pt.x, pt.y, pt.z));
    }
    offset += count;
    clusterClouds.push_back(std::move(cluster));
  }

  // === 调 IMM-UKF-JPDAF 跟踪（输入/输出均在 livox_frame 下）===
  PointCloud<PointXYZ>         targetPoints;   // 中心/代表点
  vector<vector<double>>       targetVandYaw;  // [v, yaw]
  vector<int>                  trackManage;    // 1/2/3 建立，5 稳定，>5 衰减，0 丢失
  vector<bool>                 isStaticVec;    // 静态标记
  vector<bool>                 isVisVec;       // 可视标记
  vector<PointCloud<PointXYZ>> visBBs;         // 可视化的框（如需要）

  // 关键：timestamp 必须用消息时间


  // * 调用主要的滤波算法，提取关键的信息去做可视化
#if 0
  immUkfJpdaf(bBoxes, timestamp,
              targetPoints, targetVandYaw,
              trackManage, isStaticVec, isVisVec, visBBs);
#endif
  // ! 扩展接口,函数改成 EkfPdaEOT()
  EkfPdaEOT(
    bBoxes,
    clusterClouds,
    timestamp,
    targetPoints, // * 显示目标的中心
    targetVandYaw,
    trackManage,
    isStaticVec,
    isVisVec,
    visBBs
  );

  // === 向量长度对齐 ===
  const size_t N = std::min({
      targetPoints.size(),
      targetVandYaw.size(),
      trackManage.size(),
      isStaticVec.size(),
      isVisVec.size()
  });

  if (N == 0) {
    ROS_WARN_THROTTLE(1.0, "[obj_track] empty outputs: pts=%zu vy=%zu mg=%zu st=%zu vis=%zu",
                      targetPoints.size(), targetVandYaw.size(),
                      trackManage.size(), isStaticVec.size(), isVisVec.size());
  } else if (N < trackManage.size() || N < targetVandYaw.size()) {
    ROS_WARN_THROTTLE(1.0, "[obj_track] size mismatch trimmed to %zu (pts=%zu vy=%zu mg=%zu st=%zu vis=%zu)",
                      N, targetPoints.size(), targetVandYaw.size(),
                      trackManage.size(), isStaticVec.size(), isVisVec.size());
  }

  // === 可视化：箭头（仅动态 && 可视） ===
  int drawn_arrows = 0;

  for (size_t i = 0; i < N; ++i) {
    if (trackManage[i] == 0)   continue; // 丢失
    if (!isVisVec[i])          continue; // 不可视
    if (isStaticVec[i])        continue; // 静态不画箭头

    const double tv   = (targetVandYaw[i].size() >= 1 ? targetVandYaw[i][0] : std::numeric_limits<double>::quiet_NaN());
    const double tyaw = (targetVandYaw[i].size() >= 2 ? targetVandYaw[i][1] : std::numeric_limits<double>::quiet_NaN());
    if (!finite_val(tv) || !finite_val(tyaw)) continue;
    if (!finite_val(targetPoints[i].x) || !finite_val(targetPoints[i].y)) continue;

    visualization_msgs::Marker arrow;
    arrow.header.frame_id = kVizFrame;
    arrow.header.stamp    = ts;                 // 用消息时间戳
    arrow.ns              = "arrows";
    arrow.id              = static_cast<int>(i);
    arrow.type            = visualization_msgs::Marker::ARROW;
    arrow.action          = visualization_msgs::Marker::ADD;
    arrow.lifetime        = ros::Duration(0.2); // 防残影
    arrow.color.g         = 1.0f;
    arrow.color.a         = 1.0f;

    // 位置
    arrow.pose.position.x = targetPoints[i].x;
    arrow.pose.position.y = targetPoints[i].y;
    arrow.pose.position.z = kVizZ;

    // 朝向（tyaw -> 四元数）
    tf::Matrix3x3 R; R.setEulerYPR(tyaw, 0, 0);
    tf::Quaternion q; R.getRotation(q);
    arrow.pose.orientation.x = q.getX();
    arrow.pose.orientation.y = q.getY();
    arrow.pose.orientation.z = q.getZ();
    arrow.pose.orientation.w = q.getW();

    // 长度用速度表示
    const double len = std::max(0.05, std::min(tv, 50.0));  // 限幅，避免爆屏
    
    arrow.scale.x = len;
    arrow.scale.y = 0.12;
    arrow.scale.z = 0.12;

    vis_pub.publish(arrow);
    ++drawn_arrows;
  }

  // === 彩点：黄(<5)、绿(==5)、红(>5)、蓝(静止) ===
  visualization_msgs::Marker pointsY, pointsG, pointsR, pointsB;

  pointsY.header.frame_id = pointsG.header.frame_id =
  pointsR.header.frame_id = pointsB.header.frame_id = kVizFrame;

  pointsY.header.stamp = pointsG.header.stamp =
  pointsR.header.stamp = pointsB.header.stamp = ts; // 用消息时间戳

  pointsY.ns = pointsG.ns = pointsR.ns = pointsB.ns = "points";

  pointsY.action = pointsG.action = pointsR.action = pointsB.action =
      visualization_msgs::Marker::ADD;

  pointsY.pose.orientation.w = pointsG.pose.orientation.w =
  pointsR.pose.orientation.w = pointsB.pose.orientation.w = 1.0;

  pointsY.id = 1; pointsG.id = 2; pointsR.id = 3; pointsB.id = 4;

  pointsY.type = pointsG.type = pointsR.type = pointsB.type =
      visualization_msgs::Marker::POINTS;

  pointsY.scale.x = pointsG.scale.x = pointsR.scale.x = pointsB.scale.x = 0.5;
  pointsY.scale.y = pointsG.scale.y = pointsR.scale.y = pointsB.scale.y = 0.5;

  pointsY.color.r = 1.0f; pointsY.color.g = 1.0f; pointsY.color.b = 0.0f; pointsY.color.a = 1.0f; // 黄
  pointsG.color.g = 1.0f; pointsG.color.a = 1.0f; // 绿
  pointsR.color.r = 1.0f; pointsR.color.a = 1.0f; // 红
  pointsB.color.b = 1.0f; pointsB.color.a = 1.0f; // 蓝

  pointsY.lifetime = pointsG.lifetime = pointsR.lifetime = pointsB.lifetime = ros::Duration(0.2);

  for (size_t i = 0; i < N; ++i) {
    if (trackManage[i] == 0) continue;

    geometry_msgs::Point p;
    p.x = targetPoints[i].x;
    p.y = targetPoints[i].y;
    p.z = kVizZ;
    if (!finite_val(p.x) || !finite_val(p.y)) continue;

    if (isStaticVec[i])            pointsB.points.push_back(p);
    else if (trackManage[i] < 5)   pointsY.points.push_back(p);
    else if (trackManage[i] == 5)  pointsG.points.push_back(p);
    else                           pointsR.points.push_back(p);
  }

  vis_pub.publish(pointsY);
  vis_pub.publish(pointsG);
  vis_pub.publish(pointsR);
  vis_pub.publish(pointsB);

  // 统计打印（每秒最多一次）
  ROS_INFO_THROTTLE(1.0,
    "[obj_track] t=%.6f boxes=%d targets=%zu drawn_arrows=%d "
    "pts Y/G/R/B = %zu/%zu/%zu/%zu",
    timestamp, box_num, targetPoints.size(), drawn_arrows,
    pointsY.points.size(), pointsG.points.size(),
    pointsR.points.size(), pointsB.points.size());
}

int main (int argc, char** argv)
{
  ros::init(argc, argv, "obj_track");
  ros::NodeHandle nh;

  // 只订阅 track_box
  ros::Subscriber sub_track = nh.subscribe("track_box", 10, track_cb);

  // 可视化话题（与 cluster 节点共用 "visualization_marker" 也可以）
  vis_pub = nh.advertise<visualization_msgs::Marker>("visualization_marker", 10);

  ros::spin();
  return 0;
}
#endif