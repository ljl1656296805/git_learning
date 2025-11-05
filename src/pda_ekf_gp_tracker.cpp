#include "object_tracking/pda_ekf_gp_tracker.h"
#include <ros/ros.h>
#include <cmath>

using Eigen::Vector3d;
using Eigen::Vector2d;
using Eigen::VectorXd;
using Eigen::MatrixXd;
using Eigen::Quaterniond;
using pcl::PointXYZ;

void EkfPdaEOT(
    const std::vector<PointCloud<PointXYZ>>& bBoxes,
    const std::vector<PointCloud<PointXYZ>>& clusterClouds,
    double timestamp,
    PointCloud<PointXYZ>& targetPoints,
    std::vector<std::vector<double>>& targetVandYaw,
    std::vector<int>& trackManage, // * 表示轨迹的质量
    std::vector<bool>& isStaticVec,
    std::vector<bool>& isVisVec,
    std::vector<PointCloud<PointXYZ>>& visBBs)
{
  static std::vector<PdaEkfGpTracker> trackers;
  static std::vector<int> lostCounters;

  // 一次性初始化 GP 和过程模型参数（和 MATLAB 脚本一致）
  static bool s_param_init = false;
  static PdaEkfGpTracker::GpParam gp1, gp2, gp3;
  static PdaEkfGpTracker::ProcessParam proc;
  if (!s_param_init) {

    gp1.kernelType   = 1;
    gp1.stdPrior     = 1.0;
    gp1.stdRadius    = 0.2;
    gp1.scaleLength  = M_PI / 5.0;
    gp1.stdMeas      = 0.2;
    gp1.symmetric    = false;

    gp2 = gp1;
    gp3 = gp1;

    proc.stdCenter = 1e-1;
    proc.stdAngVel = 4e-1;
    proc.lambda    = 0.99;
    proc.T         = 0.1;

    s_param_init = true;
    ROS_INFO_STREAM("[EOT] GP/Process params initialized.");
  }

  const double MAX_ASSOC_DIST = 3.0;  // 最近邻距离阈值
  const int    MAX_LOST       = 4;    // 连续丢帧阈值

  const int M = static_cast<int>(clusterClouds.size());
  const int N = static_cast<int>(trackers.size());

  ROS_DEBUG_STREAM("[EOT] --- frame t=" << timestamp
                   << " | M detections=" << M
                   << " | N trackers=" << N);

  // 1) 计算每个聚类的 3D 质心
  std::vector<Eigen::Vector3d> measCenters(M, Eigen::Vector3d::Zero());
  for (int i = 0; i < M; ++i) {
    if (!clusterClouds[i].empty()) {
      Eigen::Vector4f c4;
      pcl::compute3DCentroid(clusterClouds[i], c4);
      measCenters[i] = c4.head<3>().cast<double>();
    }
  }

  // 2) 构造 N×M 距离矩阵
  Eigen::MatrixXd distMat = Eigen::MatrixXd::Constant(
      std::max(1, N), std::max(1, M),
      std::numeric_limits<double>::infinity());

  for (int i = 0; i < N; ++i) {
    Eigen::Vector3d c_pred = trackers[i].getCenter();
    for (int j = 0; j < M; ++j) {
      distMat(i, j) = (c_pred - measCenters[j]).norm();
    }
  }

  // 3) 最近邻匹配：每个检测选择最近的 tracker
  std::vector<int>  assignedTracker(M, -1);
  std::vector<bool> trackerMatched(N, false);

  for (int j = 0; j < M; ++j) {
    double minDist = MAX_ASSOC_DIST;
    int bestI = -1;
    for (int i = 0; i < N; ++i) {
      if (trackerMatched[i]) continue;
      double d = distMat(i, j);
      if (d < minDist) {
        minDist = d;
        bestI   = i;
      }
    }
    if (bestI != -1) {
      assignedTracker[j] = bestI;
      trackerMatched[bestI] = true;
      ROS_DEBUG_STREAM("[EOT] detection#" << j
                       << " matched tracker#" << bestI
                       << " (dist=" << minDist << ")");
    } else {
      ROS_DEBUG_STREAM("[EOT] detection#" << j
                       << " has no NN tracker, will create new.");
    }
  }

  // 4) 更新已匹配目标
  for (int j = 0; j < M; ++j) {
    int i = assignedTracker[j];
    if (i >= 0 && i < N) {
      trackers[i].update(clusterClouds[j], timestamp); // TODO ：主要的计算量来源
      if (i < static_cast<int>(lostCounters.size()))
        lostCounters[i] = 0;
    }
  }

  // 5) 未匹配 tracker 丢失计数 + 标记
  for (int i = 0; i < N; ++i) {
    if (!trackerMatched[i]) {
      if (i >= static_cast<int>(lostCounters.size()))
        lostCounters.resize(trackers.size(), 0);
      lostCounters[i]++;
      ROS_DEBUG_STREAM("[EOT] tracker#" << i
                       << " lost_count=" << lostCounters[i]);
      if (lostCounters[i] > MAX_LOST) {
        trackers[i].markLost();
        ROS_DEBUG_STREAM("[EOT] tracker#" << i << " marked LOST");
      }
    }
  }

  // 删除真正丢失的 tracker
  for (int i = static_cast<int>(trackers.size()) - 1; i >= 0; --i) {
    if (trackers[i].isLost()) {
      ROS_DEBUG_STREAM("[EOT] tracker#" << i << " removed");
      trackers.erase(trackers.begin() + i);
      if (i < static_cast<int>(lostCounters.size())) // ! 存疑
        lostCounters.erase(lostCounters.begin() + i);
    }
  }

  // 6) 为未匹配检测新建 tracker，对象里面区分使用点目标或扩展目标跟踪
  for (int j = 0; j < M; ++j) {
    if (assignedTracker[j] == -1 && !clusterClouds[j].empty()) {
      ROS_DEBUG_STREAM("[EOT] create new GP-EOT tracker for detection#" << j);
      trackers.emplace_back(timestamp, clusterClouds[j],
                            gp1, gp2, gp3, proc);
      lostCounters.push_back(0);
    }
  }

  // 7) 整理输出给 obj_track_node 可视化使用
  targetPoints.clear();
  targetVandYaw.clear();
  trackManage.clear();
  isStaticVec.clear();
  isVisVec.clear();
  visBBs.clear();

  for (size_t i = 0; i < trackers.size(); ++i) {
    Eigen::Vector3d c = trackers[i].getCenter();
    double v   = trackers[i].getVelocity();
    double yaw = trackers[i].getYaw();

    double L   = trackers[i].getLengthApprox(); // TODO ：初步的可视化用于显示
    double W   = trackers[i].getWidthApprox();

    targetPoints.push_back(PointXYZ(c.x(), c.y(), c.z()));
    targetVandYaw.push_back({v, yaw, L, W});

    // TODO ： 这里需要对动静物体和稳定非稳定物体做区分
    trackManage.push_back(5);      // 暂时先都当“稳定目标”
    isStaticVec.push_back(false);  // 暂不做静态/动态判别

    isVisVec.push_back(true);

    ROS_DEBUG_STREAM("[EOT] tracker#" << i
                     << " c=(" << c.transpose() << ")"
                     << " v=" << v
                     << " yaw=" << yaw
                     << " L=" << L
                     << " W=" << W);
  }

  ROS_DEBUG_STREAM("[EOT] frame done: trackers=" << trackers.size());
}


#if 0
// 初始化有问题，只需要传参数初始就行了，状态和参数等由EkfPdaEOT进行传入
// 还是使用20个基础角度作为径向的输入角度
PdaEkfGpTracker::PdaEkfGpTracker(double t0,
                                 const pcl::PointCloud<pcl::PointXYZ>& initCloud,
                                 const Eigen::Vector3d& initPos,
                                 const Eigen::Vector3d& initVel,
                                 const Eigen::Vector3d& initAngVel,
                                 const Eigen::Quaterniond& initQuat,
                                 const GpParam& gp1,
                                 const GpParam& gp2,
                                 const GpParam& gp3,
                                 const ProcessParam& proc,
                                 bool isInitPhase)
  : gp1_(gp1), gp2_(gp2), gp3_(gp3), proc_(proc),
    lastStamp_(t0), initialized_(true), lost_(false),
    initPhase_(isInitPhase)
{
    numBasis_ = isInitPhase ? 0 : 20;  // 初始化阶段不建 GP basis
    const int stateDim = 12 + 3 * numBasis_;
    x_.resize(stateDim);
    x_.setZero();

    // === 基本状态初始化 ===
    Eigen::Vector4f c;
    Eigen::Vector3d center = initPos;
    if (!initCloud.empty() && center.isZero(1e-6)) {
        pcl::compute3DCentroid(initCloud, c);
        center = c.head<3>().cast<double>();
    }

    x_.segment<3>(0) = center;
    x_.segment<3>(3) = initVel;
    x_.segment<3>(6) = Eigen::Vector3d::Zero();  // quaternion deviation
    x_.segment<3>(9) = initAngVel;

    // GP 部分初始化
    if (numBasis_ > 0) {
        x_.segment(12, numBasis_).setZero();
        x_.segment(12 + numBasis_, numBasis_).setZero();
        x_.segment(12 + 2 * numBasis_, numBasis_).setZero();

        basisAngles_.resize(numBasis_);
        for (int i = 0; i < numBasis_; ++i)
            basisAngles_(i) = 2.0 * M_PI * i / numBasis_;

        invP0_extent1_ = computeInverseGpCov(basisAngles_, gp1_, 1e-6);
        invP0_extent2_ = computeInverseGpCov(basisAngles_, gp2_, 1e-6);
        invP0_extent3_ = computeInverseGpCov(basisAngles_, gp3_, 1e-6);
    }

    P_ = 1e-3 * Eigen::MatrixXd::Identity(stateDim, stateDim);
    q_ = initQuat;
    meanS_ = 1.0;
    stdS_  = 0.2;

    ROS_INFO_STREAM("[PdaEkfGpTracker] created @" << t0
                    << " phase=" << (isInitPhase ? "INIT" : "STABLE")
                    << " center=" << center.transpose());
}
#endif

// ! 新的构造函数
PdaEkfGpTracker::PdaEkfGpTracker(double t0,
                                 const pcl::PointCloud<pcl::PointXYZ>& initCloud)
{
  phase_       = INIT_POINT_PHASE;
  age_         = 0;
  framesSinceFormed_ = 0;
  lastStamp_   = t0;
  initialized_ = true;
  lost_        = false;

  // 计算点云质心和平均 z
  Eigen::Vector4f c4;
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  double z_mean = 0.0;

  if (!initCloud.empty()) {
    pcl::compute3DCentroid(initCloud, c4);
    c = c4.head<3>().cast<double>();
    for (const auto& p : initCloud.points) z_mean += p.z;
    z_mean /= std::max(1.0, (double)initCloud.size());
  }
  z_cv_ = z_mean;

  // CV 状态 [x,y,vx,vy]
  x_cv_.setZero();
  x_cv_(0) = c.x();
  x_cv_(1) = c.y();
  x_cv_(2) = 0.0;
  x_cv_(3) = 0.0;
  yaw_cv_  = 0.0;

  P_cv_ = Eigen::Matrix4d::Identity();
  P_cv_(0,0) = P_cv_(1,1) = 1.0;   // 位置方差
  P_cv_(2,2) = P_cv_(3,3) = 1.0;   // 速度方差

  // 先不分配 GP 状态，等切到 EXTENDED_PHASE 再分配
  numBasis_ = 0;
  x_.resize(0);
  P_.resize(0,0);
  q_ = Eigen::Quaterniond(1,0,0,0);

  ROS_INFO_STREAM("[Tracker] INIT_POINT_PHASE created @t=" << t0
                  << " center=" << c.transpose());
}


// 推荐构造：初始化点目标状态 + 保存 GP 参数，但暂不进入 GP 扩展阶段
PdaEkfGpTracker::PdaEkfGpTracker(double t0,
                                 const PointCloud& init_cloud,
                                 const GpParam& gp1,
                                 const GpParam& gp2,
                                 const GpParam& gp3,
                                 const ProcessParam& proc)
  : gp1_(gp1), gp2_(gp2), gp3_(gp3), proc_(proc),
    lastStamp_(t0), initialized_(true), lost_(false)
{
  phase_ = INIT_POINT_PHASE;

  formedCounter_ = 0;
  lastSize_ = 0.0;
  lastCenter_ = Eigen::Vector3d::Zero();
  lastYaw_ = 0.0;

  // === 只初始化【点目标】状态：x_ 的前 12 维 ===
  x_.resize(12);
  x_.setZero();

  // 用点云质心作为初始中心
  Eigen::Vector3d c0 = Eigen::Vector3d::Zero();
  if (!init_cloud.empty()) {
    for (const auto& p : init_cloud.points) {
      c0 += Eigen::Vector3d(p.x, p.y, p.z);
    }
    c0 /= std::max(1.0, (double)init_cloud.size());
  }

  // 初始速度先置零（后续在 updatePointPhase 通过差分估计）
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d w0 = Eigen::Vector3d::Zero();

  x_.segment<3>(0) = c0;
  x_.segment<3>(3) = v0;
  x_.segment<3>(6) = a0; // ! a并不是加速度，而是姿态偏移
  x_.segment<3>(9) = w0; // * w是角速度

  // 初始协方差：只对 12 维定义
  P_ = 1e-2 * Eigen::MatrixXd::Identity(12, 12);

  // 初始姿态：在 INIT 阶段可以先设为 0 yaw
  q_ = Eigen::Quaterniond(1, 0, 0, 0); // ! 初始值应该为初始姿态（相对于雷达的坐标系）

  // 先不分配 GP 的 basisAngles_/invP0 等，等切换到 EXTENDED 再初始化
  numBasis_ = 0;
  meanS_ = 5.0 / 6.0;          // 和 MATLAB 一样
  stdS_  = std::sqrt(1.0 / 18.0);

  lastCenter_ = c0;
  lastYaw_    = 0.0; // ! 注意姿态是需要通过bbox进行初始化
  // ! 在点目标跟踪中这些方法有涉及

  ROS_INFO_STREAM("[Tracker] INIT_POINT_PHASE created @t=" << t0
                  << " center=" << c0.transpose());
}

#if 0
// 简单构造：用默认 GP / 过程参数
PdaEkfGpTracker::PdaEkfGpTracker(double t0,
                                 const PointCloud& initCloud)
{
  GpParam gp_default;
  ProcessParam proc_default;
  *this = PdaEkfGpTracker(t0, initCloud,
                          gp_default, gp_default, gp_default,
                          proc_default);
}
#endif

#if 0 // * 一开始写的构造函数
PdaEkfGpTracker::PdaEkfGpTracker(double t0, const pcl::PointCloud<pcl::PointXYZ>& initCloud)
{
    // 初始化基础状态
    lastStamp_ = t0;
    initialized_ = true;
    lost_ = false;

    // --- 计算点云质心 ---
    Eigen::Vector4f c;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    if (!initCloud.empty()) {
        pcl::compute3DCentroid(initCloud, c);
        center = c.head<3>().cast<double>();
    }

    // === 状态向量基本初始化 ===
    numBasis_ = 20;  // 默认较小，可根据需要调整
    x_.resize(12 + 3 * numBasis_);
    x_.setZero();

    // 中心和速度初始化
    x_.segment<3>(0) = center;          // c
    x_.segment<3>(3) = Eigen::Vector3d::Zero(); // v
    x_.segment<3>(6) = Eigen::Vector3d::Zero(); // a
    x_.segment<3>(9) = Eigen::Vector3d::Zero(); // w

    // 三个 GP 扩展的初值全 0
    if (numBasis_ > 0) {
        x_.segment(12, numBasis_).setZero();
        x_.segment(12 + numBasis_, numBasis_).setZero();
        x_.segment(12 + 2*numBasis_, numBasis_).setZero();
    }

    // 初始协方差
    const int stateDim = x_.size();
    P_ = 1e-3 * Eigen::MatrixXd::Identity(stateDim, stateDim);

    // 初始姿态
    q_ = Eigen::Quaterniond(1, 0, 0, 0); // TODO ： 初始姿态是需要进行估计的

    // GP 相关参数可设为默认值
    gp1_ = GpParam();
    gp2_ = GpParam();
    gp3_ = GpParam();
    proc_ = ProcessParam();

    // 初始化基函数角度
    basisAngles_.resize(numBasis_);
    for (int i = 0; i < numBasis_; ++i)
        basisAngles_(i) = 2.0 * M_PI * i / numBasis_;

    // 默认形状参数
    meanS_ = 1.0;
    stdS_  = 0.2;

    ROS_DEBUG_STREAM("[PdaEkfGpTracker] new simple tracker created @t=" << t0
                     << " | center=(" << center.transpose() << ")"
                     << " | numBasis=" << numBasis_);
}
#endif

#if 0
// TODO ： 传入的参数还不够
// ===== 构造函数：初始化 GP + 初始状态 =====
PdaEkfGpTracker::PdaEkfGpTracker(double t0,
                                 const PointCloud& init_cloud,
                                 const GpParam& gp1,
                                 const GpParam& gp2,
                                 const GpParam& gp3,
                                 const ProcessParam& proc)
  : gp1_(gp1), gp2_(gp2), gp3_(gp3), proc_(proc),
    lastStamp_(t0), initialized_(true), lost_(false)
{
  numBasis_ = 50;  // 和 MATLAB 一致
  basisAngles_.resize(numBasis_);
  for (int i = 0; i < numBasis_; ++i)
    basisAngles_(i) = 2.0 * M_PI * i / numBasis_;

  // 缩放参数（和 MATLAB 示例一样）
  meanS_ = 5.0 / 6.0;
  stdS_  = std::sqrt(1.0 / 18.0);

  // 初始 GP 协方差逆
  invP0_extent1_ = computeInverseGpCov(basisAngles_, gp1_, 1e-6);
  invP0_extent2_ = computeInverseGpCov(basisAngles_, gp2_, 1e-6);
  invP0_extent3_ = computeInverseGpCov(basisAngles_, gp3_, 1e-6);

  const int stateDim = 12 + 3 * numBasis_;
  x_.setZero(stateDim);
  P_.setZero(stateDim, stateDim);

  // 初始化中心 c0 用点云质心
  Vector3d c0 = Vector3d::Zero();
  if (!init_cloud.empty()) {
    for (const auto& p : init_cloud.points) {
      c0 += Vector3d(p.x, p.y, p.z);
    }
    c0 /= std::max(1.0, (double)init_cloud.size());
  }
  Vector3d v0(0.5, 0, 0);   // 可按需调整
  Vector3d a0 = Vector3d::Zero();
  Vector3d w0 = Vector3d::Zero();

  x_.segment<3>(0)  = c0;
  x_.segment<3>(3)  = v0;
  x_.segment<3>(6)  = a0;
  x_.segment<3>(9)  = w0;
  VectorXd f0 = VectorXd::Constant(numBasis_, 0.0);
  x_.segment(12,             numBasis_) = f0; // f1
  x_.segment(12 + numBasis_, numBasis_) = f0; // f2
  x_.segment(12 + 2*numBasis_, numBasis_) = f0; // f3

  // 初始协方差
  P_.block<3,3>(0,0)   = 0.1 * MatrixXd::Identity(3,3);    // c
  P_.block<3,3>(3,3)   = 0.1 * MatrixXd::Identity(3,3);    // v
  P_.block<3,3>(6,6)   = 1e-4 * MatrixXd::Identity(3,3);   // a
  P_.block<3,3>(9,9)   = 1e-4 * MatrixXd::Identity(3,3);   // w
  P_.block(12, 12, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp1_);
  P_.block(12 + numBasis_, 12 + numBasis_, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp2_);
  P_.block(12 + 2*numBasis_, 12 + 2*numBasis_, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp3_);

  // 初始四元数
  q_ = Quaterniond(1, 0, 0, 0); // TODO ： 这个初始化是有很大问题的

  ROS_INFO_STREAM("[GP-EOT] tracker init at t=" << t0
                  << " c0=" << c0.transpose());
}
#endif

#if 0
// TODO ： 数据处理的接口
// ===== 公共接口：update =====
bool PdaEkfGpTracker::update(const PointCloud& measCloud, double timestamp)
{
  if (lost_) return false;
  double dt = timestamp - lastStamp_;
  if (dt <= 0) dt = proc_.T;
  lastStamp_ = timestamp;

  // 将 PCL 点云转换为 Eigen 向量列表
  std::vector<Vector3d> meas;
  meas.reserve(measCloud.size());
  for (const auto& p : measCloud.points) {
    meas.emplace_back(p.x, p.y, p.z);
  }

  ROS_DEBUG_STREAM("[GP-EOT] update, dt=" << dt
                   << "  meas size=" << meas.size());

  // TODO ： 这个点云量测的数量需要降低，配合后面的correct,因为只是处理外围的轮廓而已

  predict(dt);
  if (!meas.empty()) {
    correct(meas);
  }

  // 更新四元数：x 中 7:9 是姿态偏差向量
  Vector3d quatDev = x_.segment<3>(6);
  q_ = applyQuatDeviation(quatDev, q_);
  x_.segment<3>(6).setZero();  // 重置偏差向量

  // 调试输出
  ROS_INFO_STREAM_THROTTLE(0.5, "[GP-EOT] c="
      << x_.segment<3>(0).transpose()
      << " v=" << x_.segment<3>(3).norm()
      << " yaw=" << getYaw());

  return true;
}
#endif

// * 统一的区分点目标和扩展目标跟踪的接口
bool PdaEkfGpTracker::update(const PointCloud& measCloud, double timestamp)
{
  if (lost_) return false;

  double dt = timestamp - lastStamp_;
  if (dt <= 0) dt = proc_.T;
  lastStamp_ = timestamp;
  age_++;

  // 把点云转成 Eigen::Vector3d 列表（后面扩展用）
  std::vector<Eigen::Vector3d> meas;
  meas.reserve(measCloud.size());
  for (const auto& p : measCloud.points) {
    meas.emplace_back(p.x, p.y, p.z);
  }

  if (phase_ == INIT_POINT_PHASE) {
    updatePointPhase(measCloud, dt);

    // 看看目标是否“成形”，满足条件则切换到扩展阶段
    if (checkFormed(measCloud)) {
      switchToExtendedPhase(measCloud);
      // 切换之后立刻用 GP 扩展进行一次预测 + 更新
      updateExtendedPhase(meas, dt);
    }
  } else { // EXTENDED_PHASE
    updateExtendedPhase(meas, dt);
  }

  // 更新姿态四元数：x 中 6:8 作为偏差
  if (x_.size() >= 9) {
    Eigen::Vector3d quatDev = x_.segment<3>(6);
    q_ = applyQuatDeviation(quatDev, q_);
    x_.segment<3>(6).setZero();
  }

  ROS_INFO_STREAM_THROTTLE(0.5, "[GP-EOT] phase="
      << (phase_ == INIT_POINT_PHASE ? "INIT" : "EXT")
      << " c=" << x_.segment<3>(0).transpose()
      << " v=" << x_.segment<3>(3).norm()
      << " yaw=" << getYaw());

  return true;
}

// TODO： 点目标跟踪的接口，姿态和速度朝向不配对的问题
void PdaEkfGpTracker::updatePointPhase(const PointCloud& measCloud, double dt)
{
  if (measCloud.empty()) {
    // 没观测就简单做一个常速度外推
    x_.segment<3>(0) += x_.segment<3>(3) * dt;
    return;
  }

  // 1) 质心 = 位置测量
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  for (const auto& p : measCloud.points) {
    c += Eigen::Vector3d(p.x, p.y, p.z);
  }
  c /= std::max(1.0, (double)measCloud.size());

  // 2) 速度 = (c - 上一帧中心) / dt
  Eigen::Vector3d v = (c - lastCenter_) / std::max(dt, 1e-3);

  x_.segment<3>(0) = c;
  x_.segment<3>(3) = v;
  lastCenter_ = c;

  // 3) 用 PCA 求主方向 yaw（XY 平面）
  if (measCloud.size() >= 4) {
    Eigen::MatrixXd M(measCloud.size(), 2);  // 只用 x,y
    for (int i = 0; i < (int)measCloud.size(); ++i) {
      M(i,0) = measCloud[i].x - c.x();
      M(i,1) = measCloud[i].y - c.y();
    }
    Eigen::Matrix2d cov = (M.transpose() * M) / measCloud.size();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov);
    Eigen::Vector2d dir = es.eigenvectors().col(1); // 最大特征值对应方向
    double yaw = std::atan2(dir.y(), dir.x());
    lastYaw_ = yaw;
    q_ = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ());
  }

  ROS_DEBUG_STREAM("[INIT_POINT] c=" << c.transpose()
                   << " v=" << v.transpose()
                   << " yaw=" << lastYaw_);
}


// * 检查物体点云外形是否成形
bool PdaEkfGpTracker::checkFormed(const PointCloud& cloud)
{
  if (cloud.empty()) {
    formedCounter_ = 0;
    return false;
  }

  // 计算 XY 平面上的 axis-aligned bbox 尺寸（很粗略）
  double xmin =  1e9, xmax = -1e9;
  double ymin =  1e9, ymax = -1e9;
  for (const auto& p : cloud.points) {
    xmin = std::min(xmin, (double)p.x);
    xmax = std::max(xmax, (double)p.x);
    ymin = std::min(ymin, (double)p.y);
    ymax = std::max(ymax, (double)p.y);
  }
  double L = std::max(0.1, xmax - xmin);
  double W = std::max(0.1, ymax - ymin);
  double sizeNow = std::max(L, W);

  double sizeVar = 0.0;
  if (lastSize_ > 0.0) {
    sizeVar = std::fabs(sizeNow - lastSize_) / lastSize_;
  }
  lastSize_ = sizeNow;

  // yaw 变化率（INIT 阶段我们把 yaw 存在 lastYaw_ 中）
  double yawRate = 0.0; // 这里简单不算，后面你可以结合历史 yaw 做滑动平均

  // 三个条件：
  // 1) 点数足够多
  bool enoughPoints = (cloud.size() > 200);   // 你可以改
  // 2) 尺寸变化不剧烈
  bool sizeStable  = (sizeVar < 0.2);         // < 20%
  // 3) yaw 不剧烈摆动（这里暂时略过，默认 true）
  bool yawStable   = true;

  if (enoughPoints && sizeStable && yawStable) {
    formedCounter_++;
  } else {
    formedCounter_ = 0;
  }

  bool formed = (formedCounter_ >= 4); // 连续 4 帧稳定
  if (formed) {
    ROS_INFO_STREAM("[Tracker] target formed, switch to EXTENDED_PHASE soon. "
                    << "size=" << sizeNow
                    << " pts=" << cloud.size());
  }
  return formed;
}

// * 切换到扩展目标跟踪，扩展出外形的状态等等
void PdaEkfGpTracker::switchToExtendedPhase(const PointCloud& initCloud)
{
  
  if (initCloud.empty()) {
    ROS_WARN("[Tracker] switchToExtendedPhase called with empty initCloud!");
    return;
  }
  if (phase_ == EXTENDED_PHASE) return;

  // === 初始化 basis angles ===
  numBasis_ = 20;  // * 使用20个基础朝向作为特征输入
  basisAngles_.resize(numBasis_);
  for (int i = 0; i < numBasis_; ++i) {
    basisAngles_(i) = 2.0 * M_PI * i / numBasis_;
  }

  // 预先计算 GP 初始协方差的逆
  invP0_extent1_ = computeInverseGpCov(basisAngles_, gp1_, 1e-6);
  invP0_extent2_ = computeInverseGpCov(basisAngles_, gp2_, 1e-6);
  invP0_extent3_ = computeInverseGpCov(basisAngles_, gp3_, 1e-6);

  // === 扩展状态维度：12 + 3N ===
  int oldDim = x_.size();           // 现在应该是 12
  int newDim = 12 + 3 * numBasis_;
  Eigen::VectorXd xNew = Eigen::VectorXd::Zero(newDim);
  xNew.head(oldDim) = x_;
  x_ = xNew;

  Eigen::MatrixXd Pnew = Eigen::MatrixXd::Zero(newDim, newDim);
  Pnew.topLeftCorner(oldDim, oldDim) = P_;
  // 扩展部分初始协方差：用 GP covariance 填对角块
  Pnew.block(12, 12, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp1_);
  Pnew.block(12 + numBasis_, 12 + numBasis_, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp2_);
  Pnew.block(12 + 2*numBasis_, 12 + 2*numBasis_, numBasis_, numBasis_) =
      computeGpCovariance(basisAngles_, basisAngles_, gp3_);
  P_ = Pnew;

  // f1,f2,f3 初值都设为 0（等价于 MATLAB 里的 meanGP=0）
  x_.segment(12, numBasis_).setZero();
  x_.segment(12 + numBasis_, numBasis_).setZero();
  x_.segment(12 + 2*numBasis_, numBasis_).setZero();

  phase_ = EXTENDED_PHASE;
  ROS_INFO_STREAM("[Tracker] switched to EXTENDED_PHASE, dim=" << newDim);
}


// * 封装之前的代码部分
void PdaEkfGpTracker::updateExtendedPhase(const std::vector<Eigen::Vector3d>& meas,
                                          double dt)
{
  if (x_.size() < 12 + 3 * numBasis_) {
    return;
  }

  // ======= 1) 过程更新（就是你之前的 predict()）=======
  const int n = x_.size();
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(n, n);

  // 线性部分：常速度模型
  for (int i = 0; i < 3; ++i) {
    F(i, 3 + i) = dt;
  }

  // 旋转部分
  Eigen::Matrix<double,6,6> Frot, Qrot;
  computeRotationalDynamics(x_.segment<3>(9), proc_.stdAngVel, dt, Frot, Qrot);
  F.block<6,6>(6,6) = Frot;

  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n, n);
  double T = dt;
  double c1 = std::pow(T,3)/3.0;
  double c2 = std::pow(T,2)/2.0;
  double c3 = T;
  Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  Eigen::MatrixXd Qlin = Eigen::MatrixXd::Zero(6,6);
  Qlin.block<3,3>(0,0) = c1 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(0,3) = c2 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(3,0) = c2 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(3,3) = c3 * proc_.stdCenter*proc_.stdCenter * I3;
  Q.block<6,6>(0,0) = Qlin;
  Q.block<6,6>(6,6) = Qrot;

  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;

  // GP 协方差 / lambda（最大熵）
  if (proc_.lambda < 1.0) {
    int idx = 12;
    int extDim = 3 * numBasis_;
    P_.block(idx, idx, extDim, extDim) /= proc_.lambda;
  }

  // ======= 2) 测量更新（就是你之前的 correct(meas)）=======
  if (meas.empty()) return;

  // 这里直接复用你已经写好的 correct(...) 内容即可，
  // 我就不再重复一整页了。
  correct(meas);  // <- 把你之前那个长函数名字叫 correct()，这里直接调用
}



// TODO ： 是否需要考虑加速度？？？
// ===== 预测步骤（对应 MATLAB Process Update）=====
void PdaEkfGpTracker::predict(double dt)
{
  const int n = x_.size();
  MatrixXd F = MatrixXd::Identity(n, n);

  // 线性运动常速度模型
  // F_lin = kron([1 T;0 1], I3)

  // ! ：角速度能够表征加速度吗？？？

  for (int i = 0; i < 3; ++i) {
    F(i, 3 + i) = dt;
  }

  // 旋转部分 6x6
  Matrix<double,6,6> Frot, Qrot;
  computeRotationalDynamics(x_.segment<3>(9), proc_.stdAngVel, dt, Frot, Qrot);
  F.block<6,6>(6,6) = Frot;

  // GP 扩展状态恒等
  // F 的后面块已经是 I

  // 过程噪声
  MatrixXd Q = MatrixXd::Zero(n, n);
  // Q_lin = kron([T^3/3 T^2/2;T^2/2 T], stdCenter^2*I3)
  double T = dt;
  MatrixXd Qlin = MatrixXd::Zero(6,6);
  double c1 = std::pow(T,3)/3.0;
  double c2 = std::pow(T,2)/2.0;
  double c3 = T;
  Eigen::Matrix3d I3 = MatrixXd::Identity(3,3);
  Qlin.block<3,3>(0,0) = c1 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(0,3) = c2 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(3,0) = c2 * proc_.stdCenter*proc_.stdCenter * I3;
  Qlin.block<3,3>(3,3) = c3 * proc_.stdCenter*proc_.stdCenter * I3;

  Q.block<6,6>(0,0) = Qlin;
  Q.block<6,6>(6,6) = Qrot;

  // TODO : 这里需要检查一下值


  // 扩展部分 Q=0

  // 预测
  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;

  // GP 协方差最大熵扩展：P_extent /= lambda
  double lambda = proc_.lambda;
  if (lambda < 1.0) {
    int idx = 12;
    int extDim = 3 * numBasis_;
    P_.block(idx, idx, extDim, extDim) /= lambda;
  }

  ROS_DEBUG_STREAM("[GP-EOT] predict done, P trace=" << P_.trace()); // * 检查迹
}

// ===== 测量更新（对应 MATLAB Measurement Update 整块）=====
void PdaEkfGpTracker::correct(const std::vector<Eigen::Vector3d>& meas)
{
  const int curNumMeas = static_cast<int>(meas.size());
  if (curNumMeas == 0) return;

  const int numStates = x_.size();
  const int Nbasis    = numBasis_;

  // 投影矩阵 P1,P2,P3
  Eigen::Matrix<double,2,3> P1, P2, P3;
  P1 << 1,0,0,
        0,1,0;
  P2 << 1,0,0,
        0,0,1;
  P3 << 0,1,0,
        0,0,1;

  // 预测的中心和各个投影的 extent
  Eigen::Vector3d predCenter = x_.segment<3>(0);
  Eigen::VectorXd ext1 = x_.segment(12,              Nbasis);
  Eigen::VectorXd ext2 = x_.segment(12 + Nbasis,     Nbasis);
  Eigen::VectorXd ext3 = x_.segment(12 + 2*Nbasis,   Nbasis);

  Eigen::Quaterniond quatPrev = q_;
  Eigen::Vector3d quatDev = x_.segment<3>(6);
  Eigen::Quaterniond quatPred = applyQuatDeviation(quatDev, quatPrev);
  Eigen::Matrix3d R_G2L = rotationGlobalToLocal(quatPred);

  const double eps = 1e-6;
  const double stdMeasGP = gp1_.stdMeas;  // 三个 GP 这里用同一测量噪声

  // 预分配
  const int dimOnePlane = 2 * curNumMeas;

  // TODO ： 这里需要降低量测的数量

  Eigen::VectorXd predMeasP1 = Eigen::VectorXd::Zero(dimOnePlane);
  Eigen::VectorXd predMeasP2 = Eigen::VectorXd::Zero(dimOnePlane);
  Eigen::VectorXd predMeasP3 = Eigen::VectorXd::Zero(dimOnePlane);

  Eigen::MatrixXd measCovP1 = Eigen::MatrixXd::Zero(dimOnePlane, dimOnePlane);
  Eigen::MatrixXd measCovP2 = Eigen::MatrixXd::Zero(dimOnePlane, dimOnePlane);
  Eigen::MatrixXd measCovP3 = Eigen::MatrixXd::Zero(dimOnePlane, dimOnePlane);

  Eigen::MatrixXd dH_dX_P1 = Eigen::MatrixXd::Zero(dimOnePlane, numStates);
  Eigen::MatrixXd dH_dX_P2 = Eigen::MatrixXd::Zero(dimOnePlane, numStates);
  Eigen::MatrixXd dH_dX_P3 = Eigen::MatrixXd::Zero(dimOnePlane, numStates);

  Eigen::MatrixXd dH_dY_P1 = Eigen::MatrixXd::Zero(dimOnePlane, 3);
  Eigen::MatrixXd dH_dY_P2 = Eigen::MatrixXd::Zero(dimOnePlane, 3);
  Eigen::MatrixXd dH_dY_P3 = Eigen::MatrixXd::Zero(dimOnePlane, 3);

  // =============== Plane 1 (XY) ===============
  for (int i = 0; i < curNumMeas; ++i) {
    const Eigen::Vector3d& measG = meas[i];

    Eigen::Vector2d p;
    Eigen::MatrixXd Hf, covMeasBasis;
    double angleL;
    computeMeasurementComponents(
        measG, x_, quatPrev, P1, gp1_,
        basisAngles_, invP0_extent1_,
        p, Hf, covMeasBasis, angleL);

    Eigen::MatrixXd H_tilda = p * Hf;   // 2×N
    Eigen::Vector3d diffG = measG - predCenter;
    Eigen::Vector2d projLocal = P1 * (R_G2L * diffG);
    Eigen::Vector2d gpRad = H_tilda * ext1;  // 2×1

    Eigen::Vector2d measModelPred = projLocal - meanS_ * gpRad;
    predMeasP1.segment<2>(2*i) = measModelPred;

    // 协方差
    Eigen::VectorXd ang(1); ang(0) = angleL;
    Eigen::MatrixXd iCovMeas = computeGpCovariance(ang, ang, gp1_);
    double iR_f = iCovMeas(0,0)
        - (covMeasBasis * invP0_extent1_ * covMeasBasis.transpose())(0,0);

    Eigen::Matrix2d iR = stdMeasGP*stdMeasGP * Eigen::Matrix2d::Identity()
        + stdS_*stdS_ * iR_f * (p * p.transpose())
        + stdS_*stdS_ * (H_tilda * (ext1 * ext1.transpose()) * H_tilda.transpose());

    measCovP1.block<2,2>(2*i, 2*i) = iR;

    // 线性化
    Eigen::Matrix<double,2,3> H_center,H_velocity,H_quatDev,H_angVel,H_meas;
    Eigen::MatrixXd H_extent;
    computeLinearizedMeasurementMatrix(
        measG, x_, quatPrev, P1, ext1,
        gp1_, basisAngles_, invP0_extent1_,
        meanS_, eps,
        H_center,H_velocity,H_quatDev,H_angVel,H_extent,H_meas);

    Eigen::MatrixXd Hrow = Eigen::MatrixXd::Zero(2, numStates);
    Hrow.block<2,3>(0,0) = H_center;
    Hrow.block<2,3>(0,3) = H_velocity;
    Hrow.block<2,3>(0,6) = H_quatDev;
    Hrow.block<2,3>(0,9) = H_angVel;
    Hrow.block(0,12,2,Nbasis) = H_extent;  // 写入 f1 段

    dH_dX_P1.block(2*i, 0, 2, numStates) = Hrow;
    dH_dY_P1.block<2,3>(2*i, 0) = H_meas;
  }

  // =============== Plane 2 (XZ) ===============
  for (int i = 0; i < curNumMeas; ++i) {
    const Eigen::Vector3d& measG = meas[i];

    Eigen::Vector2d p;
    Eigen::MatrixXd Hf, covMeasBasis;
    double angleL;
    computeMeasurementComponents(
        measG, x_, quatPrev, P2, gp2_,
        basisAngles_, invP0_extent2_,
        p, Hf, covMeasBasis, angleL);

    Eigen::MatrixXd H_tilda = p * Hf;
    Eigen::Vector3d diffG = measG - predCenter;
    Eigen::Vector2d projLocal = P2 * (R_G2L * diffG);
    Eigen::Vector2d gpRad = H_tilda * ext2;

    Eigen::Vector2d measModelPred = projLocal - meanS_ * gpRad;
    predMeasP2.segment<2>(2*i) = measModelPred;

    Eigen::VectorXd ang(1); ang(0) = angleL;
    Eigen::MatrixXd iCovMeas = computeGpCovariance(ang, ang, gp2_);
    double iR_f = iCovMeas(0,0)
        - (covMeasBasis * invP0_extent2_ * covMeasBasis.transpose())(0,0);

    Eigen::Matrix2d iR = stdMeasGP*stdMeasGP * Eigen::Matrix2d::Identity()
        + stdS_*stdS_ * iR_f * (p * p.transpose())
        + stdS_*stdS_ * (H_tilda * (ext2 * ext2.transpose()) * H_tilda.transpose());

    measCovP2.block<2,2>(2*i, 2*i) = iR;

    Eigen::Matrix<double,2,3> H_center,H_velocity,H_quatDev,H_angVel,H_meas;
    Eigen::MatrixXd H_extent;
    computeLinearizedMeasurementMatrix(
        measG, x_, quatPrev, P2, ext2,
        gp2_, basisAngles_, invP0_extent2_,
        meanS_, eps,
        H_center,H_velocity,H_quatDev,H_angVel,H_extent,H_meas);

    Eigen::MatrixXd Hrow = Eigen::MatrixXd::Zero(2, numStates);
    Hrow.block<2,3>(0,0) = H_center;
    Hrow.block<2,3>(0,3) = H_velocity;
    Hrow.block<2,3>(0,6) = H_quatDev;
    Hrow.block<2,3>(0,9) = H_angVel;
    Hrow.block(0,12+Nbasis,2,Nbasis) = H_extent;  // 写 f2 段

    dH_dX_P2.block(2*i, 0, 2, numStates) = Hrow;
    dH_dY_P2.block<2,3>(2*i, 0) = H_meas;
  }

  // =============== Plane 3 (YZ) ===============
  for (int i = 0; i < curNumMeas; ++i) {
    const Eigen::Vector3d& measG = meas[i];

    Eigen::Vector2d p;
    Eigen::MatrixXd Hf, covMeasBasis;
    double angleL;
    computeMeasurementComponents(
        measG, x_, quatPrev, P3, gp3_,
        basisAngles_, invP0_extent3_,
        p, Hf, covMeasBasis, angleL);

    Eigen::MatrixXd H_tilda = p * Hf;
    Eigen::Vector3d diffG = measG - predCenter;
    Eigen::Vector2d projLocal = P3 * (R_G2L * diffG);
    Eigen::Vector2d gpRad = H_tilda * ext3;

    Eigen::Vector2d measModelPred = projLocal - meanS_ * gpRad;
    predMeasP3.segment<2>(2*i) = measModelPred;

    Eigen::VectorXd ang(1); ang(0) = angleL;
    Eigen::MatrixXd iCovMeas = computeGpCovariance(ang, ang, gp3_);
    double iR_f = iCovMeas(0,0)
        - (covMeasBasis * invP0_extent3_ * covMeasBasis.transpose())(0,0);

    Eigen::Matrix2d iR = stdMeasGP*stdMeasGP * Eigen::Matrix2d::Identity()
        + stdS_*stdS_ * iR_f * (p * p.transpose())
        + stdS_*stdS_ * (H_tilda * (ext3 * ext3.transpose()) * H_tilda.transpose());

    measCovP3.block<2,2>(2*i, 2*i) = iR;

    Eigen::Matrix<double,2,3> H_center,H_velocity,H_quatDev,H_angVel,H_meas;
    Eigen::MatrixXd H_extent;
    computeLinearizedMeasurementMatrix(
        measG, x_, quatPrev, P3, ext3,
        gp3_, basisAngles_, invP0_extent3_,
        meanS_, eps,
        H_center,H_velocity,H_quatDev,H_angVel,H_extent,H_meas);

    Eigen::MatrixXd Hrow = Eigen::MatrixXd::Zero(2, numStates);
    Hrow.block<2,3>(0,0) = H_center;
    Hrow.block<2,3>(0,3) = H_velocity;
    Hrow.block<2,3>(0,6) = H_quatDev;
    Hrow.block<2,3>(0,9) = H_angVel;
    Hrow.block(0,12+2*Nbasis,2,Nbasis) = H_extent;  // 写 f3 段

    dH_dX_P3.block(2*i, 0, 2, numStates) = Hrow;
    dH_dY_P3.block<2,3>(2*i, 0) = H_meas;
  }

  // === 合并三个投影 ===
  const int totalDim = 3 * dimOnePlane;  // 3 × (2M) = 6M

  Eigen::VectorXd predMeas(totalDim);
  predMeas << predMeasP1, predMeasP2, predMeasP3;

  Eigen::MatrixXd dH_dX(totalDim, numStates);
  dH_dX << dH_dX_P1,
           dH_dX_P2,
           dH_dX_P3;

  Eigen::MatrixXd measCov = Eigen::MatrixXd::Zero(totalDim, totalDim);
  measCov.block(0,              0,               dimOnePlane, dimOnePlane) = measCovP1;
  measCov.block(dimOnePlane,    dimOnePlane,     dimOnePlane, dimOnePlane) = measCovP2;
  measCov.block(2*dimOnePlane,  2*dimOnePlane,   dimOnePlane, dimOnePlane) = measCovP3;

  // 目标残差为 0 - predMeas（隐式测量 h(x,y)=0）
  Eigen::VectorXd ztilde = -predMeas;

  Eigen::MatrixXd S = dH_dX * P_ * dH_dX.transpose() + measCov;
  Eigen::MatrixXd K = P_ * dH_dX.transpose() * S.inverse();

  x_ += K * ztilde;
  Eigen::MatrixXd I = Eigen::MatrixXd::Identity(numStates, numStates);
  P_ = (I - K * dH_dX) * P_;
  P_ = 0.5 * (P_ + P_.transpose());

  ROS_DEBUG_STREAM("[GP-EOT] correct: S.trace=" << S.trace()
                   << "  K.trace=" << K.trace());
}


// ===== 一些 getter =====
Eigen::Vector3d PdaEkfGpTracker::getCenter() const {
  return x_.segment<3>(0);
}
double PdaEkfGpTracker::getVelocity() const {
  return x_.segment<3>(3).norm();
}
double PdaEkfGpTracker::getYaw() const {
  Eigen::Vector3d euler = q_.toRotationMatrix().eulerAngles(2,1,0);
  return euler[0];
}

// TODO ：这个可视化并不直观，可以暂时取平均的width和length
double PdaEkfGpTracker::getLengthApprox() const {
  // 简单示意：取 f1 的 max-min 作为长度近似
  
  // 如果 GP 还没初始化（INIT_POINT 阶段），返回一个安全默认值
  if (numBasis_ <= 0 || x_.size() < 12 + numBasis_) {
    // TODO: 可以根据 bbox 粗略估计，这里先给个默认 4m
    return 4.0;
  }

  Eigen::VectorXd f1 = x_.segment(12, numBasis_);
  if (f1.size() == 0) {
    return 4.0;
  }
  
  // Eigen::VectorXd f1 = x_.segment(12, numBasis_);
  double maxv = f1.maxCoeff();
  double minv = f1.minCoeff();
  double L = maxv - minv;

  // 再做一下健壮性保护
  if (!std::isfinite(L) || L <= 0.1) {
    L = 4.0;
  }
  return L;
}
double PdaEkfGpTracker::getWidthApprox() const {
  // 如果 GP 还没初始化（INIT_POINT 阶段），返回一个安全默认值
  if (numBasis_ <= 0 || x_.size() < 12 + 2 * numBasis_) {
    // TODO: 同理，给个默认宽度
    return 1.8;
  }
  // 同理或者用 f2/f3
  Eigen::VectorXd f2 = x_.segment(12+numBasis_, numBasis_);
  if (f2.size() == 0) {
    return 1.8;
  }

  double maxv = f2.maxCoeff();
  double minv = f2.minCoeff();
  double W = maxv - minv;

  if (!std::isfinite(W) || W <= 0.1) {
    W = 1.8;
  }
  return W;
  // return f2.maxCoeff() - f2.minCoeff();
}

// * 工具函数

Eigen::MatrixXd PdaEkfGpTracker::computeGpCovariance(
    const Eigen::VectorXd& a1,
    const Eigen::VectorXd& a2,
    const GpParam& gp) const
{

  if (a1.size() == 0 || a2.size() == 0) {
    ROS_ERROR("[GP] computeGpCovariance: empty input! a1=%ld a2=%ld",
              (long)a1.size(), (long)a2.size());
    return Eigen::MatrixXd::Zero(1,1);  // 防止崩溃
  }

  const int n1 = a1.size();
  const int n2 = a2.size();
  Eigen::MatrixXd K(n1, n2);

  for (int i = 0; i < n1; ++i) {
    for (int j = 0; j < n2; ++j) {
      double diff = a1(i) - a2(j);
      double val = 0.0;
      if (gp.kernelType == 1) {  // periodic squared exponential
        if (gp.symmetric) {
          // 对象关于 π 对称 -> 周期 π
          double s = std::sin(diff);
          val = gp.stdPrior*gp.stdPrior *
                std::exp(- (s*s) / (2.0 * gp.scaleLength*gp.scaleLength));
        } else {
          // 周期 2π
          double s = std::sin(0.5 * diff);
          val = gp.stdPrior*gp.stdPrior *
                std::exp(- 2.0 * (s*s) / (gp.scaleLength*gp.scaleLength));
        }
      }
      K(i, j) = val;
    }
  }

  // + stdRadius^2
  K.array() += gp.stdRadius * gp.stdRadius;
  return K;
}

Eigen::MatrixXd PdaEkfGpTracker::computeInverseGpCov(
    const Eigen::VectorXd& basis,
    const GpParam& gp,
    double eps) const
{
  if (basis.size() == 0) {
    ROS_ERROR("[GP] computeInverseGpCov: empty basis!");
    return Eigen::MatrixXd::Identity(1,1);
  }

  Eigen::MatrixXd P0 = computeGpCovariance(basis, basis, gp);
  P0 += eps * Eigen::MatrixXd::Identity(P0.rows(), P0.cols());
  // 直接用 LDLT 求逆（可视为 MATLAB chol+inv 的等价数值方法）
  Eigen::LDLT<Eigen::MatrixXd> ldlt(P0);
  Eigen::MatrixXd I = Eigen::MatrixXd::Identity(P0.rows(), P0.cols());
  return ldlt.solve(I);
}

Eigen::Matrix3d PdaEkfGpTracker::rotationGlobalToLocal(
    const Eigen::Quaterniond& q) const
{
  // MATLAB 形式是 R_from_G_to_L = R(q)^T
  return q.toRotationMatrix().transpose();
}

Eigen::Quaterniond PdaEkfGpTracker::applyQuatDeviation(
    const Eigen::Vector3d& a,
    const Eigen::Quaterniond& qIn) const
{
  // MATLAB: qa = 1/sqrt(4+norm(a)) * [a; 2]
  double na = a.norm();
  double denom = std::sqrt(4.0 + na);
  Eigen::Vector4d qa_vec;
  qa_vec.head<3>() = a;
  qa_vec(3) = 2.0;
  qa_vec /= denom;

  Eigen::Quaterniond qa(qa_vec(3), qa_vec(0), qa_vec(1), qa_vec(2));  // [w,x,y,z]
  Eigen::Quaterniond qOut = qa * qIn;   // 对应 quat_product(qa, qIn)
  qOut.normalize();
  return qOut;
}


Eigen::Matrix3d PdaEkfGpTracker::skew(const Eigen::Vector3d& x) const
{
  Eigen::Matrix3d S;
  S <<     0, -x(2),  x(1),
        x(2),     0, -x(0),
       -x(1),  x(0),     0;
  return S;
}

// TODO ： 旋转矩阵的转移函数 后续的公式检查
void PdaEkfGpTracker::computeRotationalDynamics(
    const Eigen::Vector3d& w,
    double stdAngVel,
    double T,
    Eigen::Matrix<double,6,6>& Frot,
    Eigen::Matrix<double,6,6>& Qrot) const
{
  double wNorm = w.norm();
  if (wNorm == 0.0) wNorm = 1e-3;

  Eigen::Matrix3d S = skew(-w);
  double c = std::cos(0.5 * T * wNorm);
  double s = std::sin(0.5 * T * wNorm);

  Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d S2 = S * S;

  Eigen::Matrix3d expMat =
      I3 + (s / wNorm) * S + ((1.0 - c) / (wNorm*wNorm)) * S2;

  // F = [expMat, T*expMat; 0, I]
  Frot.setZero();
  Frot.block<3,3>(0,0) = expMat;
  Frot.block<3,3>(0,3) = T * expMat;
  Frot.block<3,3>(3,3) = I3;

  // G 矩阵
  Eigen::Matrix3d G11 =
      T*I3
      + (2.0/(wNorm*wNorm)) * (1.0 - c) * S
      + (1.0/(wNorm*wNorm)) * (T - 2.0/wNorm * s) * S2;

  Eigen::Matrix3d G12 =
      0.5*T*T*I3
      + (1.0/(wNorm*wNorm)) * (4.0/wNorm * s - 2.0*T*c) * S
      + (1.0/(wNorm*wNorm)) *
        (0.5*T*T + 2.0/wNorm*T*s + 4.0/(wNorm*wNorm)*(c - 1.0)) * S2;

  Eigen::Matrix<double,6,6> G;
  G.setZero();
  G.block<3,3>(0,0) = G11;
  G.block<3,3>(0,3) = G12;
  G.block<3,3>(3,3) = T * I3;

  Eigen::Matrix<double,6,3> B;
  B.setZero();
  B.block<3,3>(3,0) = I3;

  Eigen::Matrix3d cov = stdAngVel * stdAngVel * I3;
  Qrot = G * B * cov * B.transpose() * G.transpose();
}

// * n平方的计算复杂度
void PdaEkfGpTracker::computeMeasurementComponents(
      const Eigen::Vector3d& measG,
      const Eigen::VectorXd& state,
      const Eigen::Quaterniond& quatPrev,
      const Eigen::Matrix<double,2,3>& Pproj,
      const GpParam& gp,
      const Eigen::VectorXd& basisAngles,
      const Eigen::MatrixXd& invP0extent,
      Eigen::Vector2d& p,
      Eigen::MatrixXd& Hf,
      Eigen::MatrixXd& covMeasBasis,
      double& angleL) const
{
  Eigen::Vector3d center = state.segment<3>(0);
  Eigen::Vector3d quatDev = state.segment<3>(6);
  Eigen::Quaterniond quat = applyQuatDeviation(quatDev, quatPrev);

  Eigen::Matrix3d R_G2L = rotationGlobalToLocal(quat);

  // 测量转到 local
  Eigen::Vector3d measL = R_G2L * (measG - center);

  // 投影到当前平面
  Eigen::Vector2d measProj = Pproj * measL;

  Eigen::Vector2d diff = measProj;
  double diffNorm = diff.norm();
  if (diffNorm < 1e-9) diffNorm = 1e-9;

  p = diff / diffNorm;  // 2×1

  angleL = std::atan2(diff(1), diff(0));
  if (angleL < 0.0) angleL += 2.0 * M_PI;

  Eigen::VectorXd ang(1);
  ang(0) = angleL;

  covMeasBasis = computeGpCovariance(ang, basisAngles, gp);  // 1×N
  Hf = covMeasBasis * invP0extent;                           // 1×N
}

// TODO ： 量测矩阵的离散化 后续检查
void PdaEkfGpTracker::computeLinearizedMeasurementMatrix(
      const Eigen::Vector3d& measG,
      const Eigen::VectorXd& state,
      const Eigen::Quaterniond& quatPrev,
      const Eigen::Matrix<double,2,3>& Pproj,
      const Eigen::VectorXd& extent,
      const GpParam& gp,
      const Eigen::VectorXd& basisAngles,
      const Eigen::MatrixXd& invP0extent,
      double meanS,
      double eps,
      Eigen::Matrix<double,2,3>& H_center,
      Eigen::Matrix<double,2,3>& H_velocity,
      Eigen::Matrix<double,2,3>& H_quatDev,
      Eigen::Matrix<double,2,3>& H_angVel,
      Eigen::MatrixXd& H_extent,
      Eigen::Matrix<double,2,3>& H_meas) const
{
  Eigen::Vector3d center = state.segment<3>(0);
  Eigen::Vector3d quatDev = state.segment<3>(6);
  Eigen::Quaterniond quat = applyQuatDeviation(quatDev, quatPrev);
  Eigen::Matrix3d R_G2L = rotationGlobalToLocal(quat);

  // 先算原始非线性测量值
  Eigen::Vector2d p;
  Eigen::MatrixXd Hf, covMeasBasis;
  double angleL;
  computeMeasurementComponents(
      measG, state, quatPrev, Pproj, gp,
      basisAngles, invP0extent,
      p, Hf, covMeasBasis, angleL);
  Eigen::MatrixXd H_tilda = p * Hf;         // 2×N
  Eigen::Vector2d measModelOriginal =
      Pproj * (R_G2L * (measG - center))
      - meanS * (H_tilda * extent);         // 2×1

  // d/d(extent)
  H_extent = - meanS * H_tilda;             // 2×N

  // d/d(center) 数值差分
  H_center.setZero();
  for (int k = 0; k < 3; ++k) {
    Eigen::VectorXd stateInc = state;
    stateInc(k) += eps;
    Eigen::Vector3d centerInc = stateInc.segment<3>(0);

    Eigen::Vector2d p_i;
    Eigen::MatrixXd Hf_i, cov_i;
    double angle_i;
    computeMeasurementComponents(
        measG, stateInc, quatPrev, Pproj, gp,
        basisAngles, invP0extent,
        p_i, Hf_i, cov_i, angle_i);
    Eigen::MatrixXd H_tilda_i = p_i * Hf_i;

    Eigen::Vector2d measInc =
        Pproj * (R_G2L * (measG - centerInc))
        - meanS * (H_tilda_i * extent);

    H_center.col(k) = (measInc - measModelOriginal) / eps;
  }

  // 速度和角速度不直接进入量测函数
  H_velocity.setZero();
  H_angVel.setZero();

  // d/d(quatDev) 数值差分
  H_quatDev.setZero();
  for (int k = 0; k < 3; ++k) {
    Eigen::VectorXd stateInc = state;
    stateInc(6 + k) += eps;

    Eigen::Vector3d quatDev_i = stateInc.segment<3>(6);
    Eigen::Quaterniond quatInc = applyQuatDeviation(quatDev_i, quatPrev);
    Eigen::Matrix3d R_G2L_inc = rotationGlobalToLocal(quatInc);

    Eigen::Vector2d p_i;
    Eigen::MatrixXd Hf_i, cov_i;
    double angle_i;
    computeMeasurementComponents(
        measG, stateInc, quatPrev, Pproj, gp,
        basisAngles, invP0extent,
        p_i, Hf_i, cov_i, angle_i);
    Eigen::MatrixXd H_tilda_i = p_i * Hf_i;

    Eigen::Vector2d measInc =
        Pproj * (R_G2L_inc * (measG - center))
        - meanS * (H_tilda_i * extent);

    H_quatDev.col(k) = (measInc - measModelOriginal) / eps;
  }

  // d/d(measG) = Pproj * R_G2L
  H_meas = Pproj * R_G2L;
}
