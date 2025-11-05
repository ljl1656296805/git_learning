#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/centroid.h>

using namespace std;
using namespace Eigen;
using pcl::PointXYZ;
using pcl::PointCloud;
using Eigen::Vector3d;

// * 外部调用函数
void EkfPdaEOT(
    const std::vector<PointCloud<PointXYZ>>& bBoxes,
    const std::vector<PointCloud<PointXYZ>>& clusterClouds,
    double timestamp,
    PointCloud<PointXYZ>& targetPoints,
    std::vector<std::vector<double>>& targetVandYaw,
    std::vector<int>& trackManage,
    std::vector<bool>& isStaticVec,
    std::vector<bool>& isVisVec,
    std::vector<PointCloud<PointXYZ>>& visBBs);

class PdaEkfGpTracker {
public:
  using PointCloud = pcl::PointCloud<pcl::PointXYZ>;

  struct GpParam {
    int   kernelType   = 1;          // 只实现周期RBF
    double stdPrior    = 1.0;
    double stdRadius   = 0.2;
    double scaleLength = M_PI / 5.0;
    double stdMeas     = 0.2;
    bool   symmetric   = false;      // * 可以调整实现对称性
  };

  struct ProcessParam {
    double stdCenter = 1e-1;
    double stdAngVel = 4e-1;
    double lambda    = 0.99;
    double T         = 0.1;          // 默认，可被 dt 覆盖
  };

  // 跟踪阶段
  enum Phase {
    INIT_POINT_PHASE,      // 点目标初始化阶段（只估计中心、速度、姿态）
    EXTENDED_PHASE         // 扩展目标阶段（用 GP 轮廓）
  };

  // TODO ： 新增的构造函数，应该需要进一步进行修改
  // 推荐使用的构造函数：传进初始点云 + GP/过程参数
  PdaEkfGpTracker(double t0,
                  const PointCloud& init_cloud,
                  const GpParam& gp1,
                  const GpParam& gp2,
                  const GpParam& gp3,
                  const ProcessParam& proc);
  PdaEkfGpTracker(double t0, const pcl::PointCloud<pcl::PointXYZ>& initCloud);

  // 主更新：输入当前点云 + 时间戳
  bool update(const PointCloud& measCloud, double timestamp);

  // 一些输出接口
  Eigen::Vector3d getCenter() const;
  double getVelocity() const;
  double getYaw() const;

  // 形状（可以先用 f1_ 的 max/min 粗略换算长度宽度）
  double getLengthApprox() const;
  double getWidthApprox()  const;

  bool isLost() const { return lost_; }
  void markLost() { lost_ = true; }

  bool isExtended() const { return phase_ == EXTENDED_PHASE; }
  Phase phase() const {return phase_;}
  int age() const {return age_;}

private:

  // * 区分两个阶段的更新
  void updatePointPhase(const PointCloud& measCloud, double dt);
  void updateExtendedPhase(const std::vector<Eigen::Vector3d>& meas, double dt);

  // * 判断目标是否成形
  bool checkFormed(const PointCloud& cloud);

  bool shouldSwitchToExtended(const PointCloud & measCloud) const;

  // ! 新增的切换函数
  void switchToExtendedPhase(const PointCloud& measCloud,
                             const GpParam& gp1,
                             const GpParam& gp2,
                             const GpParam& gp3,
                             const ProcessParam& proc);
  void switchToExtendedPhase(const PointCloud& initCloud);

  void extractContourPointsXY(const PointCloud& cloud,
                              std::vector<Eigen::Vector3d>& out) const;

  // === 核心 EKF 步骤 ===
  void predict(double dt);
  void correct(const std::vector<Eigen::Vector3d>& meas);

  // === 与 MATLAB 对应的辅助函数 ===
  Eigen::MatrixXd computeGpCovariance(const Eigen::VectorXd& a1,
                                      const Eigen::VectorXd& a2,
                                      const GpParam& gp) const;

  Eigen::MatrixXd computeInverseGpCov(const Eigen::VectorXd& basis,
                                      const GpParam& gp, double eps) const;

  void computeRotationalDynamics(const Eigen::Vector3d& w,
                                 double stdAngVel, double T,
                                 Eigen::Matrix<double,6,6>& Frot,
                                 Eigen::Matrix<double,6,6>& Qrot) const;

  Eigen::Matrix3d rotationGlobalToLocal(const Eigen::Quaterniond& q) const;
  Eigen::Quaterniond applyQuatDeviation(const Eigen::Vector3d& a,
                                        const Eigen::Quaterniond& qIn) const;

  Eigen::Matrix3d skew(const Eigen::Vector3d& x) const;

  // measurement model components (对应 compute_measurement_model_components)
  void computeMeasurementComponents(
      const Eigen::Vector3d& measG,
      const Eigen::VectorXd& state,
      const Eigen::Quaterniond& quatPrev,
      const Eigen::Matrix<double,2,3>& Pproj,
      const GpParam& gp,
      const Eigen::VectorXd& basisAngles,
      const Eigen::MatrixXd& invP0extent,
      Eigen::Vector2d& p,                // 单位方向
      Eigen::MatrixXd& Hf,               // H_f
      Eigen::MatrixXd& covMeasBasis,     // k(uk, uf)
      double& angleL) const;             // angle in local frame

  // linearization (对应 compute_linearized_measurement_matrix)
  void computeLinearizedMeasurementMatrix(
      const Eigen::Vector3d& measG,
      const Eigen::VectorXd& state,
      const Eigen::Quaterniond& quatPrev,
      const Eigen::Matrix<double,2,3>& Pproj,
      const Eigen::VectorXd& extent,     // 对应当前投影的 f_i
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
      Eigen::Matrix<double,2,3>& H_meas) const;

private:

  // ! 点目标跟踪时期的状态
  Eigen::Vector4d x_cv_;
  Eigen::Matrix4d P_cv_;
  double z_cv_;
  double yaw_cv_; 

  // === 状态 ===
  Eigen::VectorXd x_;        // [c(3), v(3), a(3), w(3), f1(N), f2(N), f3(N)]
  Eigen::MatrixXd P_;
  Eigen::Quaterniond q_;     // 全局四元数

  // === 参数 ===
  int numBasis_;
  Eigen::VectorXd basisAngles_;      // (N×1)
  GpParam gp1_, gp2_, gp3_;
  ProcessParam proc_;

  Eigen::MatrixXd invP0_extent1_;
  Eigen::MatrixXd invP0_extent2_;
  Eigen::MatrixXd invP0_extent3_;

  double meanS_;
  double stdS_;
  double lastStamp_;
  bool initialized_;
  bool lost_;

  // === 阶段与成形判据 ===
  Phase phase_ = INIT_POINT_PHASE;

  int age_ = 0;
  int frameSinceFormed_ = 0; // ! ???

  int   formedCounter_;        // 连续满足“成形”条件的帧数
  double lastSize_;            // 上一帧包围盒长度（用于判断稳定）
  Eigen::Vector3d lastCenter_;
  double lastYaw_;
};
