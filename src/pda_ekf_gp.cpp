// pda_ekf_gp.cpp
// C++14, ROS1, Eigen, PCL
// 实现基于 GP 的扩展目标跟踪：EkfPdaEOT 接口
#include <vector>
#include <deque>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <chrono>
#include <ros/ros.h>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include "object_tracking/pda_ekf_gp.h"

using Eigen::Matrix2d;
using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using Eigen::VectorXd;
using pcl::PointCloud;
using pcl::PointXYZ;

// -------------------- 小工具 --------------------
static inline bool finite_val(double v) {
  return std::isfinite(v) && std::abs(v) < 1e8;
}
static inline double wrapAngle(double a) {
  while (a > M_PI)  a -= 2.0*M_PI;
  while (a < -M_PI) a += 2.0*M_PI;
  return a;
}

// -------- bbox 中心（与旧代码一致的稳健方式） --------
static inline Vector2d bboxCenter2D(const PointCloud<PointXYZ>& b) {
  if (b.size() < 4) return Vector2d::Zero();
  auto p1 = b[0], p2 = b[1], p3 = b[2], p4 = b[3];
  double S1 = ((p4.x-p2.x)*(p1.y-p2.y) - (p4.y-p2.y)*(p1.x-p2.x))/2.0;
  double S2 = ((p4.x-p2.x)*(p2.y-p3.y) - (p4.y-p2.y)*(p2.x-p3.x))/2.0;
  double denom = S1 + S2 + 1e-9;
  double cx = p1.x + (p3.x - p1.x) * S1 / denom;
  double cy = p1.y + (p3.y - p1.y) * S1 / denom;
  return Vector2d(cx, cy); // ! 返回4点中心
}

static inline Vector3d clusterCentroid3D(const PointCloud<PointXYZ>& c) {
  if (c.empty()) return Vector3d::Zero();
  double sx=0, sy=0, sz=0;
  const size_t n = c.size();
  for (size_t i=0;i<n;++i) {
    sx += c[i].x; sy += c[i].y; sz += c[i].z;
  }
  return Vector3d(sx/n, sy/n, sz/n);
} // ! 显示点

// ================== GP 核 & 角度差工具 ==================

struct GPParams {
  int    kernelType     = 1;        // 1: SE periodic, 2: Matern 3/2, 3: Matern 5/2
  double stdPrior       = 1.0;
  double stdRadius      = 0.2;
  double scaleLength    = M_PI/8.0;
  bool   isObjectSymmetric = false;
  double stdMeasGP      = 0.1;
  double meanGP         = 0.0;
};

// 球坐标差角：输入(az, el)
static double angleBetweenSpherical(double az1,double el1,double az2,double el2) {
  double ce1 = std::cos(el1), se1 = std::sin(el1);
  double ce2 = std::cos(el2), se2 = std::sin(el2);
  double ca1 = std::cos(az1), sa1 = std::sin(az1);
  double ca2 = std::cos(az2), sa2 = std::sin(az2);

  double val = ce1*ce2*(ca1*ca2 + sa1*sa2) + se1*se2;
  if (val > 1.0)  val = 1.0;
  if (val < -1.0) val = -1.0;
  return std::acos(val);
} // ! 论文中计算差距的方法

// 计算差角矩阵 Δ(i,j)，arg1/2: [N×2] (az, el)
static MatrixXd computeDiffMatrix(const MatrixXd& inp1, const MatrixXd& inp2) {
  const int n1 = (int)inp1.rows();
  const int n2 = (int)inp2.rows();
  MatrixXd D(n1,n2);
  for (int i=0;i<n1;++i) {
    double az1 = inp1(i,0), el1 = inp1(i,1);
    for (int j=0;j<n2;++j) {
      double az2 = inp2(j,0), el2 = inp2(j,1);
      D(i,j) = angleBetweenSpherical(az1,el1,az2,el2);
    }
  }
  return D;
} // ! 供核函数矩阵计算使用

// GP 协方差
static MatrixXd computeGPCovariance(const MatrixXd& arg1,
                                    const MatrixXd& arg2,
                                    const GPParams& gp)
{
  if (arg1.size()==0 || arg2.size()==0) {
    ROS_WARN_THROTTLE(5.0, "[GP-EOT] computeGPCovariance: empty args");
    return MatrixXd::Zero(arg1.rows(), arg2.rows());
  }

  MatrixXd diff = computeDiffMatrix(arg1, arg2);
  const int n1 = (int)arg1.rows();
  const int n2 = (int)arg2.rows();
  MatrixXd K(n1,n2);

  if (gp.kernelType == 1) {
    if (gp.isObjectSymmetric) {
      // periodic with pi
      for (int i=0;i<n1;++i)
        for (int j=0;j<n2;++j) {
          double s = std::sin(diff(i,j));
          K(i,j) = gp.stdPrior*gp.stdPrior *
                   std::exp( -(s*s)/(2.0*gp.scaleLength*gp.scaleLength) )
                   + gp.stdRadius*gp.stdRadius;
        }
    } else {
      // periodic with 2π
      for (int i=0;i<n1;++i)
        for (int j=0;j<n2;++j) {
          double d = diff(i,j);
          K(i,j) = gp.stdPrior*gp.stdPrior *
                   std::exp( -(d*d)/(2.0*gp.scaleLength*gp.scaleLength) )
                   + gp.stdRadius*gp.stdRadius;
        }
    }
  } else if (gp.kernelType == 2) {
    // Matern 3/2
    const double a = std::sqrt(3.0)/gp.scaleLength;
    for (int i=0;i<n1;++i)
      for (int j=0;j<n2;++j) {
        double d = diff(i,j);
        K(i,j) = gp.stdPrior*gp.stdPrior*(1.0 + a*d)*std::exp(-a*d);
      }
  } else {
    // Matern 5/2
    const double a = std::sqrt(5.0)/gp.scaleLength;
    for (int i=0;i<n1;++i)
      for (int j=0;j<n2;++j) {
        double d = diff(i,j);
        K(i,j) = gp.stdPrior*gp.stdPrior*
                 (1.0 + a*d + 5.0/(3.0*gp.scaleLength*gp.scaleLength)*d*d)
                 * std::exp(-a*d);
      }
  }
  return K;
} // ! 计算K

// ================== 姿态 & 旋转（与 MATLAB 一致） ==================

static inline Matrix3d skewSymmetric(const Vector3d& x) {
  Matrix3d S;
  S << 0,    -x(2),  x(1),
       x(2),  0,    -x(0),
      -x(1),  x(0),  0;
  return S;
} // ! 作用是什么？？？

static inline Vector4d quatProduct(const Vector4d& q1, const Vector4d& q2) {
  Vector3d v1 = q1.head<3>(), v2 = q2.head<3>();
  double s1 = q1(3), s2 = q2(3);
  Vector4d out;
  out.head<3>() = s1*v2 + s2*v1 - v1.cross(v2);
  out(3) = s1*s2 - v1.dot(v2);
  return out;
} // ! 四元数的积

// 与 MATLAB: qa = 1/sqrt(4+norm(a)) * [a;2]
static inline Vector4d applyQuatDeviation(const Vector3d& a, const Vector4d& qIn) {
  double denom = std::sqrt(4.0 + a.norm());
  Vector4d qa;
  qa.head<3>() = a / denom;
  qa(3) = 2.0 / denom;
  Vector4d qOut = quatProduct(qa, qIn);
  double n = qOut.norm();
  if (n > 0) qOut /= n;
  return qOut;
} // ! 状态a到四元数的函数

// Global→Local 旋转矩阵：x_L = R * x_G
static inline Matrix3d rotationMatrixFromGlobalToLocal(const Vector4d& quat) {
  Vector3d q  = quat.head<3>();
  double   q4 = quat(3);
  Matrix3d I  = Matrix3d::Identity();
  Matrix3d R  = ( (q4*q4 - q.dot(q))*I + 2.0*q*q.transpose() - 2.0*q4*skewSymmetric(q) ).transpose();
  return R;
} // ! 四元数到旋转矩阵

// 角速度子系统离散化（与 MATLAB compute_rotational_dynamics 一致）
static inline void computeRotationalDynamics(const Vector3d& w,
                                             double stdAngVel,
                                             double T,
                                             Eigen::Matrix<double,6,6>& Frot,
                                             Eigen::Matrix<double,6,6>& Qrot)
{
  Vector3d wm = w;
  double wNorm = wm.norm();
  if (wNorm < 1e-3) wNorm = 1e-3;

  Matrix3d S = skewSymmetric(-wm);
  double c = std::cos(0.5*T*wNorm);
  double s = std::sin(0.5*T*wNorm);
  Matrix3d expMat = Matrix3d::Identity() + (s/wNorm)*S + ((1.0-c)/(wNorm*wNorm))*(S*S);

  // F = [expMat, T*expMat; 0, I]
  Frot.setZero();
  Frot.block<3,3>(0,0) = expMat;
  Frot.block<3,3>(0,3) = T*expMat;
  Frot.block<3,3>(3,3) = Matrix3d::Identity();

  // G 矩阵
  Matrix3d G11 = T*Matrix3d::Identity()
               + (2.0/(wNorm*wNorm))*(1.0-c)*S
               + (1.0/(wNorm*wNorm))*(T - 2.0/wNorm*s)*(S*S);
  Matrix3d G12 = 0.5*T*T*Matrix3d::Identity()
               + (1.0/(wNorm*wNorm))*(4.0/wNorm*s - 2.0*T*c)*S
               + (1.0/(wNorm*wNorm))*(0.5*T*T + 2.0/wNorm*T*s
                                      + 4.0/(wNorm*wNorm)*(c-1.0))*(S*S);
  Matrix3d G21 = Matrix3d::Zero();
  Matrix3d G22 = T*Matrix3d::Identity();

  Eigen::Matrix<double,6,6> G;
  G.setZero();
  G.block<3,3>(0,0) = G11;
  G.block<3,3>(0,3) = G12;
  G.block<3,3>(3,0) = G21;
  G.block<3,3>(3,3) = G22;

  // B = G * [0; I]
  Eigen::Matrix<double,6,3> B = G.block<6,3>(0,3);

  Matrix3d cov = stdAngVel*stdAngVel*Matrix3d::Identity();
  Qrot = B * cov * B.transpose();
} // ! 姿态变化的状态方程的离散化

// ================== GP-EOT 3D 单目标滤波器 ==================
struct GPETT3D {
  // 状态：[c(3), v(3), a(3), w(3), f(N)]
  VectorXd  x;           // size = 12 + N
  Vector4d  q;           // 四元数
  MatrixXd  P;           // 协方差
  GPParams  gp;
  MatrixXd  basisAngles; // [N×2], (az, el)
  MatrixXd  invK0;       // K0^{-1}

  // 参数
  double T          = 0.1;
  double stdCenter  = 1e-1; // 线运动过程噪声
  double stdAngVel  = 1e-1;
  double lambdaME   = 0.99; // maximum-entropy 缩放
  double eps        = 1e-6;

  void init(const Vector3d& c0,
            const Vector3d& v0,
            const Vector4d& q0,
            const Vector3d& w0,
            const MatrixXd& basisAnglesIn,
            const GPParams& gpIn)
  {
    gp          = gpIn;
    basisAngles = basisAnglesIn;

    const int N = (int)basisAngles.rows();
    if (N <= 0) {
      ROS_ERROR("[GP-EOT] init: basisAngles rows <= 0!");
      return;
    }

    x = VectorXd::Zero(12+N);
    x.segment<3>(0)  = c0;
    x.segment<3>(3)  = v0;
    x.segment<3>(6)  = Vector3d::Zero(); // 姿态偏差 a
    x.segment<3>(9)  = w0;               // 角速度
    x.segment(12,N).setConstant(gp.meanGP);

    q = q0;

    P = MatrixXd::Zero(12+N,12+N);
    P.block<3,3>(0,0)   = 0.1   * Matrix3d::Identity(); // P_c
    P.block<3,3>(3,3)   = 0.1   * Matrix3d::Identity(); // P_v
    P.block<3,3>(6,6)   = 1e-5  * Matrix3d::Identity(); // P_a
    P.block<3,3>(9,9)   = 1.0   * Matrix3d::Identity(); // P_w

    MatrixXd K0 = computeGPCovariance(basisAngles, basisAngles, gp);
    P.block(12,12,N,N) = K0;

    // invK0: 使用 Cholesky
    MatrixXd K0_reg = K0 + eps*MatrixXd::Identity(N,N);
    Eigen::LLT<MatrixXd> chol(K0_reg);
    if (chol.info() != Eigen::Success) {
      ROS_ERROR("[GP-EOT] invK0 Cholesky failed, basisAngles rows=%d", N);
      invK0 = MatrixXd::Identity(N,N);
    } else {
      invK0 = chol.solve(MatrixXd::Identity(N,N));
    }
  }

  // 预测
  void predict() {
    const int N = (int)basisAngles.rows();
    if (N <= 0) return;
    const int n = 12+N;

    // 线运动：CV
    Eigen::Matrix<double,6,6> Flin = Eigen::Matrix<double,6,6>::Identity();
    Flin.block<3,3>(0,3) = T * Matrix3d::Identity();

    Eigen::Matrix<double,6,6> Qlin = Eigen::Matrix<double,6,6>::Zero();
    Qlin.block<3,3>(0,0) = (stdCenter*stdCenter)*( (T*T*T/3.0) * Matrix3d::Identity() );
    Qlin.block<3,3>(0,3) = (stdCenter*stdCenter)*( (T*T/2.0)   * Matrix3d::Identity() );
    Qlin.block<3,3>(3,0) = Qlin.block<3,3>(0,3);
    Qlin.block<3,3>(3,3) = (stdCenter*stdCenter)*( T * Matrix3d::Identity() );

    // 角速度子系统
    Eigen::Matrix<double,6,6> Frot, Qrot;
    computeRotationalDynamics(x.segment<3>(9), stdAngVel, T, Frot, Qrot);

    // 组装大 F, Q
    MatrixXd F = MatrixXd::Identity(n,n);
    F.block<6,6>(0,0) = Flin;
    F.block<6,6>(6,6) = Frot;

    MatrixXd Q = MatrixXd::Zero(n,n);
    Q.block<6,6>(0,0) = Qlin;
    Q.block<6,6>(6,6) = Qrot; // extent 的 Q 在 covariance 上体现 maximum-entropy

    // 状态预测
    x.segment<3>(0) += T * x.segment<3>(3); // c = c + T v

    VectorXd aw(6);
    aw << x.segment<3>(6), x.segment<3>(9);
    aw = Frot * aw;
    x.segment<3>(6) = aw.head<3>();
    x.segment<3>(9) = aw.tail<3>();

    // 更新四元数并重置 a
    q = applyQuatDeviation(x.segment<3>(6), q);
    x.segment<3>(6).setZero();

    // 协方差预测
    P = F * P * F.transpose() + Q;
    // maximum-entropy: P_f = P_f / lambda
    P.block(12,12,N,N) = (1.0/lambdaME) * P.block(12,12,N,N);
  }

  // 用点云更新
  void updateWithCluster(const PointCloud<PointXYZ>& clu) {
    const int Nf = (int)basisAngles.rows();
    if (Nf <= 0) {
      ROS_ERROR_THROTTLE(2.0, "[GP-EOT] updateWithCluster: basisAngles empty");
      return;
    }

    const int nx = 12+Nf;
    const int m  = (int)clu.size();
    if (m <= 0) {
      ROS_DEBUG("[GP-EOT] empty cluster, skip update");
      return;
    }

    // 为防止维度过大，这里可以下采样（可根据需要调小）
    PointCloud<PointXYZ> used = clu;

    const int step = 3; // 每 5 个点取 1 个


    if (m > 100) {
      used.clear();
      for (int i=0;i<m;i+=step) used.push_back(clu[i]);
    }
    const int mu = (int)used.size();

    VectorXd z(3*mu), h(3*mu);
    h.setZero();
    MatrixXd R = MatrixXd::Zero(3*mu,3*mu);
    MatrixXd H = MatrixXd::Zero(3*mu, nx);

    Vector3d c = x.segment<3>(0);
    Vector3d a_dev = x.segment<3>(6);
    Vector4d q_now = applyQuatDeviation(a_dev, q);
    VectorXd f = x.segment(12,Nf);
    const MatrixXd& invK = invK0;

    for (int i=0;i<mu;++i) {
      Vector3d zi(used[i].x, used[i].y, used[i].z);
      z.segment<3>(3*i) = zi;

      // measurement model
      Vector3d diff = zi - c;
      double normd = diff.norm();
      if (normd < 1e-9) normd = 1e-9;
      Vector3d p = diff / normd;

      Matrix3d Rg2l = rotationMatrixFromGlobalToLocal(q_now);
      Vector3d diffL = Rg2l * p;
      double azL = std::atan2(diffL(1), diffL(0));
      if (azL < 0) azL += 2.0*M_PI;
      double elL = std::atan2(diffL(2),
                              std::sqrt(diffL(0)*diffL(0) + diffL(1)*diffL(1)));
      Eigen::Matrix<double,1,2> angL;
      angL << azL, elL;

      // k(u, uf)
      MatrixXd covMeasBasis = computeGPCovariance(angL, basisAngles, gp); // 1×N
      Eigen::RowVectorXd Hf = covMeasBasis * invK;

      double r = Hf * f + gp.meanGP*(1.0 - Hf.sum());
      Vector3d hi = c + p * r;
      h.segment<3>(3*i) = hi;

      // 协方差
      MatrixXd kuu = computeGPCovariance(angL, angL, gp); // 1×1
      MatrixXd iRf = kuu - covMeasBasis * invK * covMeasBasis.transpose(); // 1×1

      Matrix3d Ri = gp.stdMeasGP*gp.stdMeasGP*Matrix3d::Identity()
                  + (iRf(0,0)) * (p * p.transpose());
      R.block<3,3>(3*i,3*i) = Ri;

      // 雅可比
      MatrixXd H_i = MatrixXd::Zero(3,nx);

      // w.r.t center c
      for (int k=0;k<3;++k) {
        VectorXd x_inc = x;
        x_inc(k) += eps;
        Vector3d c2 = x_inc.segment<3>(0);
        Vector3d diff2 = zi - c2;
        double nd2 = diff2.norm();
        if (nd2 < 1e-9) nd2 = 1e-9;
        Vector3d p2 = diff2/nd2;

        Vector3d diffL2 = Rg2l * p2;
        double az2 = std::atan2(diffL2(1), diffL2(0));
        if (az2 < 0) az2 += 2.0*M_PI;
        double el2 = std::atan2(diffL2(2),
                                std::sqrt(diffL2(0)*diffL2(0)+diffL2(1)*diffL2(1)));
        Eigen::Matrix<double,1,2> ang2;
        ang2 << az2, el2;
        MatrixXd cov2 = computeGPCovariance(ang2, basisAngles, gp);
        Eigen::RowVectorXd Hf2 = cov2 * invK;
        double r2 = Hf2 * f + gp.meanGP*(1.0 - Hf2.sum());
        Vector3d hi2 = c2 + p2 * r2;
        H_i.block<3,1>(0,k) = (hi2 - hi)/eps;
      }

      // w.r.t orientation dev a (x[6..8])
      for (int k=0;k<3;++k) {
        VectorXd x_inc = x;
        x_inc(6+k) += eps;
        Vector3d a2 = x_inc.segment<3>(6);
        Vector4d q2 = applyQuatDeviation(a2, q);
        Matrix3d Rg2l2 = rotationMatrixFromGlobalToLocal(q2);
        Vector3d diffL2 = Rg2l2 * p;
        double az2 = std::atan2(diffL2(1), diffL2(0));
        if (az2 < 0) az2 += 2.0*M_PI;
        double el2 = std::atan2(diffL2(2),
                                std::sqrt(diffL2(0)*diffL2(0)+diffL2(1)*diffL2(1)));
        Eigen::Matrix<double,1,2> ang2;
        ang2 << az2, el2;
        MatrixXd cov2 = computeGPCovariance(ang2, basisAngles, gp);
        Eigen::RowVectorXd Hf2 = cov2 * invK;
        double r2 = Hf2 * f + gp.meanGP*(1.0 - Hf2.sum());
        Vector3d hi2 = c + p * r2;
        H_i.block<3,1>(0,6+k) = (hi2 - hi)/eps;
      }

      // w.r.t f
      H_i.block(0,12,3,Nf) = p * Hf;

      H.block(3*i,0,3,nx) = H_i;
    }

    // EKF 更新
    MatrixXd S = H*P*H.transpose() + R;
    if (!S.allFinite()) {
      ROS_ERROR_THROTTLE(1.0, "[GP-EOT] S has NaN/inf, skip update");
      return;
    }

    Eigen::FullPivLU<MatrixXd> lu(S);
    if (!lu.isInvertible()) {
      ROS_ERROR_THROTTLE(1.0, "[GP-EOT] S is singular, skip update");
      return;
    }

    MatrixXd K = P * H.transpose() * lu.inverse();
    VectorXd y = z - h;

    x = x + K*y;

    // 更新姿态
    Vector3d a_dev_new = x.segment<3>(6);
    q = applyQuatDeviation(a_dev_new, q);
    x.segment<3>(6).setZero();

    MatrixXd I = MatrixXd::Identity(nx,nx);
    P = (I - K*H) * P;
    P = 0.5*(P + P.transpose());

    if (!P.allFinite() || !x.allFinite()) {
      ROS_ERROR_THROTTLE(1.0, "[GP-EOT] NaN detected after update");
    }
  }

  Vector3d center()  const { return x.segment<3>(0); }
  Vector3d velocity() const { return x.segment<3>(3); }
  Vector4d quat()    const { return q; }

  // 近似 (l,w)
  std::pair<double,double> approxLW() const {
    const int Nf = (int)basisAngles.rows();
    if (Nf <= 0) return {NAN,NAN};
    const MatrixXd& invK = invK0;
    const VectorXd  f    = x.segment(12,Nf);

    auto rayR = [&](double az,double el)->double {
      Eigen::Matrix<double,1,2> a;
      a<<az,el;
      MatrixXd k = computeGPCovariance(a, basisAngles, gp);
      Eigen::RowVectorXd Hf = k * invK;
      return Hf * f + gp.meanGP*(1.0 - Hf.sum());
    };

    double rx = rayR(0.0,0.0);
    double ry = rayR(M_PI/2.0,0.0);
    if (!finite_val(rx) || !finite_val(ry)) return {NAN,NAN};
    return {2.0*std::abs(rx), 2.0*std::abs(ry)};
  }
};

// ================== Track 管理（NN 关联） ==================
// TODO 这个轨迹管理可以分成两个阶段，初始化的阶段和稳定估计的阶段
// TODO 目标进入视场后进入初始化阶段：得到大概的物体轮廓并且积累初始化的外形点云,可以采用点目标跟踪的方法
// TODO 获得全部必要的信息后进行实际的扩展目标跟踪
// TODO 目标离开视场可以不用考虑（假设跟踪过程中外形已经稳定）
// TODO 在EkfPdaEOT中增添初始化的阶段，假设先积累4到5帧的数据作为初步的外形

struct Track {
  GPETT3D filt;
  size_t  id = 0;
  int age   = 0;
  int hits  = 0;
  int misses= 0;
  bool isVis = true;
  std::deque<double> v_hist;
  PointCloud<PointXYZ> lastBBox;
};

static std::vector<Track> g_tracks;
static size_t g_next_id      = 1;
static bool   g_tracks_inited= false;
static double g_last_ts      = 0.0;

// basisAngles & GP 参数只初始化一次
static bool    g_basis_inited = false;
static MatrixXd g_basisAngles;
static GPParams g_gp;

// 关联参数
static const double kNN_dist_th    = 4.0;
static const int    kMaxMiss       = 8;
static const int    kMinHitsStab   = 3;

// 静止判定
static const int    kStaticWin     = 8;
static const double kStaticOn      = 0.25;
static const double kStaticOff     = 0.35;

// 最近邻关联
static void associateNN(const std::vector<Vector3d>& predCenters,
                        const std::vector<Vector3d>& measCenters,
                        std::vector<int>& trk2meas,
                        std::vector<int>& meas2trk)
{
  struct Edge { int t, m; double d; };
  const int T = (int)predCenters.size();
  const int M = (int)measCenters.size();
  trk2meas.assign(T, -1);
  meas2trk.assign(M, -1);
  if (T==0 || M==0) return;

  std::vector<Edge> edges;
  edges.reserve(T*M);
  for (int t=0;t<T;++t) {
    for (int m=0;m<M;++m) {
      double d = (predCenters[t] - measCenters[m]).head<2>().norm();
      if (d <= kNN_dist_th) {
        Edge e; e.t=t; e.m=m; e.d=d;
        edges.push_back(e);
      }
    }
  }

  struct Cmp {
    static bool less(const Edge& a, const Edge& b) { return a.d < b.d; }
  };
  std::sort(edges.begin(), edges.end(), Cmp::less);

  std::vector<char> tu(T,0), mu(M,0);
  for (size_t i=0;i<edges.size();++i) {
    const Edge& e = edges[i];
    if (!tu[e.t] && !mu[e.m]) {
      trk2meas[e.t] = e.m;
      meas2trk[e.m] = e.t;
      tu[e.t] = mu[e.m] = 1;
    }
  }
}

// ================== 主接口：EkfPdaEOT ==================
void EkfPdaEOT(
  const std::vector<PointCloud<PointXYZ>>& bBoxes,
  const std::vector<PointCloud<PointXYZ>>& clusterClouds,
  double timestamp,
  PointCloud<PointXYZ>& targetPoints,
  std::vector<std::vector<double>>& targetVandYaw,
  std::vector<int>& trackManage,
  std::vector<bool>& isStaticVec,
  std::vector<bool>& isVisVec,
  std::vector<PointCloud<PointXYZ>>& visBBs)
{
    // ! 时间统计
    auto t1 = std::chrono::steady_clock::now();

  targetPoints.clear();
  targetVandYaw.clear();
  trackManage.clear();
  isStaticVec.clear();
  isVisVec.clear();
  visBBs.clear();

  const size_t M = bBoxes.size();

  // 初始化基角 & GP 参数（只做一次）
  if (!g_basis_inited) {
    const int Naz = 20;
    const int Nel = 10;
    g_basisAngles.resize(Naz*Nel, 2);
    int idx = 0;
    for (int i=0;i<Naz;++i) {
      double az = (2.0*M_PI)*i/Naz;
      for (int j=0;j<Nel;++j) {
        double el = -M_PI/3.0 + (2.0*M_PI/3.0)*j/(Nel-1);
        g_basisAngles(idx,0) = az;
        g_basisAngles(idx,1) = el;
        ++idx;
      }
    }
    g_gp.kernelType        = 1;
    g_gp.stdPrior          = 1.0;
    g_gp.stdRadius         = 0.2;
    g_gp.scaleLength       = M_PI/8.0;
    g_gp.isObjectSymmetric = false;
    g_gp.stdMeasGP         = 0.1;
    g_gp.meanGP            = 0.0;

    ROS_INFO("[GP-EOT] BasisAngles rows=%d  GP(scale=%.3f,stdPrior=%.2f)",
             (int)g_basisAngles.rows(), g_gp.scaleLength, g_gp.stdPrior);
    g_basis_inited = true;
  }

  double dt = g_tracks_inited ? (timestamp - g_last_ts) : 0.1;
  if (!(dt > 1e-4 && dt < 0.5)) dt = 0.1;
  g_last_ts = timestamp;

  auto t_start = std::chrono::steady_clock::now();
  ROS_INFO("[GP-EOT] ===== Frame begin t=%.3f  tracks=%zu  boxes=%zu",
           timestamp, g_tracks.size(), M);

  // 构造量测中心
  std::vector<Vector3d> measCenters;
  measCenters.reserve(M);
  for (size_t i=0;i<M;++i) {
    Vector3d mu = clusterCentroid3D(
      (i<clusterClouds.size() ? clusterClouds[i] : PointCloud<PointXYZ>()));
    if (!mu.allFinite()) {
      Vector2d c2 = bboxCenter2D(bBoxes[i]);
      mu = Vector3d(c2.x(), c2.y(), 0.0);
    }
    measCenters.push_back(mu);
  }

  // 预测
  if (!g_tracks_inited) {
    ROS_WARN("[GP-EOT] first frame: create %zu tracks", M);
    for (size_t i=0;i<M;++i) {
      Track tr;
      tr.id = g_next_id++;
      Vector3d c0 = measCenters[i];
      Vector3d v0(0,0,0), w0(0,0,0);
      Vector4d q0; q0 << 0,0,0,1;
      tr.filt.T = dt;
      tr.filt.init(c0, v0, q0, w0, g_basisAngles, g_gp);
      tr.lastBBox = bBoxes[i];
      tr.age = 1;
      tr.hits = 1;
      tr.misses = 0;
      tr.isVis = (bBoxes[i].size() >= 4);
      g_tracks.push_back(std::move(tr));
    }
    g_tracks_inited = true;
  } else {
    for (auto& tr : g_tracks) {
      tr.filt.T = dt;
      tr.filt.predict();
    }
  }

  // 关联
  std::vector<Vector3d> predCenters;
  predCenters.reserve(g_tracks.size());
  for (auto& tr : g_tracks) {
    predCenters.push_back(tr.filt.center());
  }

  std::vector<int> trk2meas, meas2trk;
  associateNN(predCenters, measCenters, trk2meas, meas2trk);

  // 更新
  std::vector<char> updated(g_tracks.size(), 0);
  for (size_t t=0; t<g_tracks.size(); ++t) {
    int m = (t<trk2meas.size() ? trk2meas[t] : -1);
    if (m < 0) continue;
    const PointCloud<PointXYZ>& clu =
      (m < (int)clusterClouds.size() ? clusterClouds[m] : PointCloud<PointXYZ>());

    g_tracks[t].filt.updateWithCluster(clu);
    g_tracks[t].lastBBox = bBoxes[m];
    g_tracks[t].age++;
    g_tracks[t].hits++;
    g_tracks[t].misses = 0;
    updated[t] = 1;

    double vmag = g_tracks[t].filt.velocity().head<2>().norm();
    g_tracks[t].v_hist.push_back(vmag);
    while ((int)g_tracks[t].v_hist.size() > kStaticWin)
      g_tracks[t].v_hist.pop_front();
  }

  // 未命中
  for (size_t t=0; t<g_tracks.size(); ++t) {
    if (!updated[t]) {
      g_tracks[t].age++;
      g_tracks[t].misses++;
      double vmag = g_tracks[t].filt.velocity().head<2>().norm();
      g_tracks[t].v_hist.push_back(vmag);
      while ((int)g_tracks[t].v_hist.size() > kStaticWin)
        g_tracks[t].v_hist.pop_front();
    }
  }

  // 新建
  for (size_t m=0; m<M; ++m) {
    if (meas2trk[m] >= 0) continue;
    Track tr;
    tr.id = g_next_id++;
    Vector3d c0 = measCenters[m];
    Vector3d v0(0,0,0), w0(0,0,0);
    Vector4d q0; q0 << 0,0,0,1;
    tr.filt.T = dt;
    tr.filt.init(c0, v0, q0, w0, g_basisAngles, g_gp);
    tr.lastBBox = bBoxes[m];
    tr.age = 1;
    tr.hits = 1;
    tr.misses = 0;
    tr.isVis = (bBoxes[m].size() >= 4);
    g_tracks.push_back(std::move(tr));
  }

  // 删除丢失太久的
  g_tracks.erase(
    std::remove_if(g_tracks.begin(), g_tracks.end(),
                   [](const Track& t){ return t.misses > kMaxMiss; }),
    g_tracks.end());

  // 输出
  for (auto& tr : g_tracks) {
    Vector3d c = tr.filt.center();
    Vector3d v = tr.filt.velocity();
    double vmag = v.head<2>().norm();

    // 速度滑窗中位数
    double vmed;
    if (tr.v_hist.empty()) vmed = vmag;
    else {
      std::vector<double> tmp(tr.v_hist.begin(), tr.v_hist.end());
      std::nth_element(tmp.begin(), tmp.begin()+tmp.size()/2, tmp.end());
      vmed = tmp[tmp.size()/2];
    }

    bool nowStatic;
    if (tr.hits <= 2) {
      nowStatic = (vmag < kStaticOn);
    } else {
      if (vmed < kStaticOn)      nowStatic = true;
      else if (vmed > kStaticOff)nowStatic = false;
      else                       nowStatic = (vmag < kStaticOn);
    }

    double yaw = std::atan2(v.y(), v.x());
    if (!finite_val(yaw)) yaw = 0.0;

    auto lw = tr.filt.approxLW();
    double L = lw.first;
    double W = lw.second;
    if (!finite_val(L) || !finite_val(W)) {
      // 回退固定值
      L = 2.0;
      W = 1.0;
    }

    PointXYZ p;
    p.x = c.x();
    p.y = c.y();
    p.z = 0.0;
    targetPoints.push_back(p);

    targetVandYaw.push_back({vmag, yaw, L, W});

    int tm = 1;
    if (tr.hits >= kMinHitsStab) tm = 5;
    else tm = std::min(3, tr.hits);
    if (tr.misses > 0 && tm == 5) tm = 5 + std::min(tr.misses, 5);

    trackManage.push_back(tm);
    isStaticVec.push_back(nowStatic);
    isVisVec.push_back(tr.isVis);
    if (tr.isVis) visBBs.push_back(tr.lastBBox);

    ROS_INFO("[trk id=%zu] v=%.2f yaw=%.2f l=%.2f w=%.2f static=%d",
             tr.id, vmag, yaw, L, W, (int)nowStatic);
  }

  auto t_end = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double,std::milli>(t_end - t_start).count();
  ROS_INFO("[GP-EOT] ===== Frame done, tracks=%zu elapsed=%.2f ms",
           g_tracks.size(), ms);


    auto t2 = std::chrono::steady_clock::now();
    ROS_INFO("[Perf] Frame cost = %.2f ms",
        std::chrono::duration<double, std::milli>(t2 - t1).count());
}


#if 0
// pda_ekf_gp_ct.cpp  -- 最近邻 + EKF(CT) + 外形(PCA) 的扩展目标跟踪
// Build: C++14, Eigen, PCL, ROS1
// 头文件保持不变: object_tracking/pda_ekf_gp.h

#include <vector>
#include <deque>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cassert>

#include <ros/ros.h>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "object_tracking/pda_ekf_gp.h"

using Eigen::Matrix2d;
using Eigen::MatrixXd;
using Eigen::Vector2d;
using Eigen::VectorXd;
using pcl::PointCloud;
using pcl::PointXYZ;

static inline double wrapAngle(double a){
  while (a >  M_PI) a -= 2*M_PI;
  while (a < -M_PI) a += 2*M_PI;
  return a;
}

static inline Vector2d bboxCenter(const PointCloud<PointXYZ>& b){
  if (b.size() < 4) return Vector2d::Zero();
  PointXYZ p1=b[0], p2=b[1], p3=b[2], p4=b[3];
  double S1 = ((p4.x - p2.x)*(p1.y - p2.y) - (p4.y - p2.y)*(p1.x - p2.x)) / 2.0;
  double S2 = ((p4.x - p2.x)*(p2.y - p3.y) - (p4.y - p2.y)*(p2.x - p3.x)) / 2.0;
  double cx = p1.x + (p3.x - p1.x) * S1 / (S1 + S2);
  double cy = p1.y + (p3.y - p1.y) * S1 / (S1 + S2);
  return Vector2d(cx, cy);
}

static inline Vector2d clusterCentroid(const PointCloud<PointXYZ>& c){
  if (c.empty()) return Vector2d::Zero();
  double sx=0, sy=0; size_t n=c.size();
  for (auto& p : c){ sx += p.x; sy += p.y; }
  return Vector2d(sx/n, sy/n);
}

static inline Matrix2d clusterScatter(const PointCloud<PointXYZ>& c, const Vector2d& mu){
  Matrix2d S = Matrix2d::Zero();
  if (c.size() < 3) { S(0,0)=S(1,1)=0.04; return S; } // ~0.2m^2
  for (auto& p : c){
    Vector2d d(p.x - mu.x(), p.y - mu.y());
    S += d * d.transpose();
  }
  S /= std::max<size_t>(1, c.size()-1);
  // 保底
  S(0,0) = std::max(1e-4, S(0,0));
  S(1,1) = std::max(1e-4, S(1,1));
  return S;
}

// ====== 从点云做二维 PCA，输出(yaw_meas, l_meas, w_meas) ======
struct ShapeMeas { double yaw; double l; double w; bool ok; };
static ShapeMeas pcaShape(const PointCloud<PointXYZ>& clu){
  ShapeMeas out; out.yaw=0.0; out.l=1.0; out.w=0.5; out.ok=false;
  if (clu.size() < 5) return out;

  Vector2d mu = clusterCentroid(clu);
  Matrix2d S = clusterScatter(clu, mu);

  Eigen::SelfAdjointEigenSolver<Matrix2d> es(S);
  if (es.info() != Eigen::Success) return out;

  // 特征值升序: [min,max]
  Eigen::Vector2d eval = es.eigenvalues();          // λ1<=λ2
  Eigen::Matrix2d evec = es.eigenvectors();         // 列向量是特征向量

  // 主轴方向取与最大特征值对应的特征向量
  Eigen::Vector2d v_max = evec.col(1);
  double yaw = std::atan2(v_max.y(), v_max.x());

  // 经验：长度/宽度与 sqrt(λ) 成正比；乘系数让尺度合理（可调）
  double k = 4.0; // 经验：2*σ→约95%，这里再乘2≈4σ
  double l = k * std::sqrt(std::max(1e-6, eval(1)));
  double w = k * std::sqrt(std::max(1e-6, eval(0)));

  // 合理限幅
  l = std::min(std::max(l, 0.3), 6.0);
  w = std::min(std::max(w, 0.2), 4.0);

  out.yaw = wrapAngle(yaw);
  out.l = l; out.w = w; out.ok = true;
  return out;
}

// ============== CT(CTRV) 扩展卡尔曼滤波器 ==============
// x = [px, py, v, yaw, omega, l, w]^T
struct CT_EKF {
  VectorXd x;  // 7x1
  MatrixXd P;  // 7x7

  CT_EKF(){
    x = VectorXd::Zero(7);
    P = MatrixXd::Identity(7,7) * 1.0;
    // 初始对形状给更大的不确定度
    P(5,5) = 2.0; P(6,6) = 2.0;
  }

  void init(const Vector2d& p, double v0, double yaw0, double w0, double l0, double w0_shape){
    x << p.x(), p.y(), v0, wrapAngle(yaw0), w0, l0, w0_shape;
    // 初始协方差
    P.setIdentity(); 
    P(0,0)=P(1,1)=0.5*0.5;
    P(2,2)=1.0; P(3,3)=0.5*0.5; P(4,4)=0.3*0.3;
    P(5,5)=0.8*0.8; P(6,6)=0.4*0.4;
  }

  void predict(double dt){
    if (dt <= 0) return;

    const double px=x(0), py=x(1), v=x(2), yaw=x(3), omg=x(4);
    const double l=x(5), w=x(6);

    double new_px=px, new_py=py, new_yaw = wrapAngle(yaw + omg*dt);
    if (std::fabs(omg) < 1e-4){
      // 直线
      new_px = px + v*std::cos(yaw)*dt;
      new_py = py + v*std::sin(yaw)*dt;
    }else{
      // 圆弧
      const double v_omg = v / omg;
      new_px = px + v_omg * ( std::sin(new_yaw) - std::sin(yaw) );
      new_py = py + v_omg * ( -std::cos(new_yaw) + std::cos(yaw) );
    }

    VectorXd xp = x;
    xp(0)=new_px; xp(1)=new_py;
    xp(2)=v; xp(3)=new_yaw; xp(4)=omg;
    xp(5)=l; xp(6)=w; // 形状保持，不在预测改变

    // 雅可比 F（对 (px,py,v,yaw,omega) 线性化）
    MatrixXd F = MatrixXd::Identity(7,7);
    if (std::fabs(omg) < 1e-4){
      // 直线近似
      F(0,2) = std::cos(yaw)*dt;
      F(1,2) = std::sin(yaw)*dt;
      F(0,3) = -v*std::sin(yaw)*dt;
      F(1,3) =  v*std::cos(yaw)*dt;
      // 对omega的导数在直线时近似0
    }else{
      const double s_yaw = std::sin(yaw),     c_yaw = std::cos(yaw);
      const double s_yaw2= std::sin(yaw+omg*dt), c_yaw2=std::cos(yaw+omg*dt);
      const double inv = 1.0 / omg;
      const double inv2= inv*inv;

      // d(px)/dv, d(px)/dyaw, d(px)/domega
      F(0,2) = (s_yaw2 - s_yaw) * inv;
      F(0,3) = v*inv * ( c_yaw2 - c_yaw );
      F(0,4) = v * (- (s_yaw2 - s_yaw) * inv2 + c_yaw2 * dt * inv );

      // d(py)/dv, d(py)/dyaw, d(py)/domega
      F(1,2) = ( -c_yaw2 + c_yaw ) * inv;
      F(1,3) = v*inv * ( s_yaw2 - s_yaw );
      F(1,4) = v * ( (c_yaw2 - c_yaw)*inv2 + s_yaw2 * dt * inv );
      
      F(3,4) = dt; // yaw 对 omega
    }

    // 过程噪声 Q（可调）
    MatrixXd Q = MatrixXd::Zero(7,7);
    const double q_pos  = 0.15; // m
    const double q_v    = 0.50; // m/s
    const double q_yaw  = 0.08; // rad
    const double q_omg  = 0.15; // rad/s
    const double q_shape= 0.05; // m (很小, 让形状缓慢漂移)

    Q(0,0)=q_pos*q_pos*dt;
    Q(1,1)=q_pos*q_pos*dt;
    Q(2,2)=q_v*q_v*dt;
    Q(3,3)=q_yaw*q_yaw*dt;
    Q(4,4)=q_omg*q_omg*dt;
    Q(5,5)=q_shape*q_shape*dt;
    Q(6,6)=q_shape*q_shape*dt;

    x = xp;
    P = F*P*F.transpose() + Q;
    x(3) = wrapAngle(x(3));
  }

  // 位置+外形+朝向联合更新: z=[px,py,yaw,l,w]^T
  void update_pos_yaw_shape(const Vector2d& z_pos,
                            bool has_yaw_meas, double z_yaw,
                            bool has_shape_meas, double z_l, double z_w,
                            const Matrix2d& Rpos,
                            double R_yaw, double R_l, double R_w)
  {
    // 组装 H (5x7) 与 z/h
    const int m = 2 + (has_yaw_meas?1:0) + (has_shape_meas?2:0);
    MatrixXd H = MatrixXd::Zero(m,7);
    VectorXd z = VectorXd::Zero(m);
    VectorXd h = VectorXd::Zero(m);
    MatrixXd R = MatrixXd::Zero(m,m);

    int row = 0;
    // pos
    H(row,0)=1; H(row,1)=0; z(row)=z_pos.x(); h(row)=x(0); R(row,row)=Rpos(0,0); row++;
    H(row,0)=0; H(row,1)=1; z(row)=z_pos.y(); h(row)=x(1); R(row,row)=Rpos(1,1); row++;

    if (has_yaw_meas){
      H(row,3)=1; 
      z(row)=z_yaw;
      h(row)=x(3);
      R(row,row)=R_yaw;
      row++;
    }
    if (has_shape_meas){
      H(row,5)=1; z(row)=z_l; h(row)=x(5); R(row,row)=R_l; row++;
      H(row,6)=1; z(row)=z_w; h(row)=x(6); R(row,row)=R_w; row++;
    }

    // yaw 残差要做角度化简
    if (has_yaw_meas){
      int idx = 2; // pos占2行，yaw排第3行（若存在）
      double e = wrapAngle(z(idx) - h(idx));
      h(idx) = z(idx) - e; // 使 y = z-h == wrap 差值
    }

    VectorXd y = z - h;
    MatrixXd S = H*P*H.transpose() + R;
    MatrixXd K = P*H.transpose() * S.inverse();

    x = x + K*y;
    x(3) = wrapAngle(x(3));
    P = (MatrixXd::Identity(7,7) - K*H) * P;
  }
};

// ================ Track 管理 ================
struct Track {
  CT_EKF ekf;
  PointCloud<PointXYZ> lastBBox;
  size_t id = 0;
  int age = 0;
  int hits = 0;
  int misses = 0;
  bool isStatic = false;
  bool isVis = false;

  // 静止判定辅助：最近位置、速度窗口
  Vector2d last_pos = Vector2d::Zero();
  bool last_pos_valid = false;
  std::deque<double> v_hist;
};

static std::vector<Track> g_tracks;
static size_t g_next_id = 1;
static bool g_inited = false;
static double g_last_ts = 0.0;

// 参数
static const double kGateDist = 6.0;    // 关联阈值（米），可改马氏距离
static const int    kMaxMiss  = 8;
static const int    kMinHitsStab = 3;
static const double kStaticVTh   = 0.40; // 静止阈值（m/s）
static const int    kStaticWin   = 6;
static const double kYawNoiseMin = (5.0*M_PI/180.0); // yaw量测最小噪声(5deg)

// 量测封装
struct Meas {
  Vector2d zpos;
  Matrix2d Rpos;
  bool have_yaw; double zyaw; double Ryaw;
  bool have_shape; double zl; double zw; double Rl; double Rw;
  PointCloud<PointXYZ> visBox;
};

static Meas makeMeasurement(const PointCloud<PointXYZ>& box,
                            const PointCloud<PointXYZ>& clu)
{
  Meas m;
  Vector2d c_box = bboxCenter(box);
  Vector2d c_clu = clusterCentroid(clu);

  // 融合中心：优先质心，退化用框中心
  bool use_clu = (clu.size() >= 5);
  Vector2d zpos = use_clu? c_clu : c_box;
  m.zpos = zpos;

  // 位置噪声：点云散布 → Rpos；若无点云，用较大常数
  if (use_clu){
    Matrix2d S = clusterScatter(clu, c_clu);
    // 限幅
    S(0,0) = std::min(std::max(S(0,0), 0.02), 1.5);
    S(1,1) = std::min(std::max(S(1,1), 0.02), 1.5);
    m.Rpos = S;
  }else{
    m.Rpos = Matrix2d::Identity() * 0.25; // 0.5m^2
  }

  // 形状与朝向（来自点云 PCA）
  ShapeMeas sm = pcaShape(clu);
  if (sm.ok){
    m.have_yaw = true;
    m.zyaw = sm.yaw;
    // yaw 噪声与点云长宽比相关：越细长越可信
    double elong = std::max(1e-3, sm.l/sm.w);
    m.Ryaw = std::max(kYawNoiseMin, (0.7/elong)) * (0.7/elong); // rad^2

    m.have_shape = true;
    m.zl = sm.l; m.zw = sm.w;
    // 形状噪声：随点数变小而增大
    double base = 0.10; // m
    m.Rl = base*base;
    m.Rw = base*base;
  }else{
    m.have_yaw = false; m.zyaw = 0.0; m.Ryaw = 1.0;
    m.have_shape = false; m.zl = 1.0; m.zw = 0.5; m.Rl = 1.0; m.Rw = 1.0;
  }

  m.visBox = box;
  return m;
}

// 关联：最近邻（用欧氏距离；如需马氏：用 Rpos^-1）
static void associateNN(const std::vector<Meas>& meas,
                        std::vector<int>& trk2meas, std::vector<int>& meas2trk)
{
  const int T = (int)g_tracks.size();
  const int M = (int)meas.size();
  trk2meas.assign(T, -1);
  meas2trk.assign(M, -1);
  if (T==0 || M==0) return;

  struct Edge { int t, m; double d; };
  std::vector<Edge> e; e.reserve(T*M);

  for (int t=0; t<T; ++t){
    Vector2d pc(g_tracks[t].ekf.x(0), g_tracks[t].ekf.x(1));
    for (int m=0; m<M; ++m){
      Vector2d z = meas[m].zpos;
      double d = (pc - z).norm(); // 简单欧氏
      if (d <= kGateDist) e.push_back(Edge{t,m,d});
    }
  }

  // gcc-7 需要显式类型的比较器
  std::sort(e.begin(), e.end(),
            [](const Edge& a, const Edge& b){ return a.d < b.d; });

  std::vector<char> used_t(T,0), used_m(M,0);
  for (size_t i=0;i<e.size();++i){
    const Edge& ed = e[i];
    if (!used_t[ed.t] && !used_m[ed.m]){
      trk2meas[ed.t] = ed.m;
      meas2trk[ed.m] = ed.t;
      used_t[ed.t] = used_m[ed.m] = 1;
    }
  }
}

// =============== 公开接口 ===============
void EkfPdaEOT(
  const std::vector<PointCloud<PointXYZ>>& bBoxes,
  const std::vector<PointCloud<PointXYZ>>& clusterClouds,
  double timestamp,
  PointCloud<PointXYZ>& targetPoints,
  std::vector<std::vector<double>>& targetVandYaw,
  std::vector<int>& trackManage,
  std::vector<bool>& isStaticVec,
  std::vector<bool>& isVisVec,
  std::vector<PointCloud<PointXYZ>>& visBBs
){
  targetPoints.clear();
  targetVandYaw.clear();
  trackManage.clear();
  isStaticVec.clear();
  isVisVec.clear();
  visBBs.clear();

  const size_t N = bBoxes.size();
  std::vector<Meas> meas; meas.reserve(N);
  for (size_t i=0;i<N;++i){
    const auto& box = bBoxes[i];
    const auto& clu = (i<clusterClouds.size()) ? clusterClouds[i] : PointCloud<PointXYZ>();
    if (box.size()<4 && clu.empty()) continue;
    meas.push_back( makeMeasurement(box, clu) );
  }

  // 时间步
  double dt = g_inited ? (timestamp - g_last_ts) : 0.1;
  if (dt < 1e-4 || dt > 0.5) dt = 0.1;
  g_last_ts = timestamp;

  // 初始化或预测
  if (!g_inited){
    for (auto& m : meas){
      Track tr;
      double v0=0.2, yaw0=0.0, w0=0.0, l0=1.0, w0s=0.5;
      if (m.have_yaw) yaw0 = m.zyaw;
      if (m.have_shape){ l0=m.zl; w0s=m.zw; }
      tr.ekf.init(m.zpos, v0, yaw0, w0, l0, w0s);
      tr.lastBBox = m.visBox;
      tr.id = g_next_id++;
      tr.age=1; tr.hits=1; tr.misses=0;
      tr.last_pos = m.zpos; tr.last_pos_valid = true;
      g_tracks.push_back(std::move(tr));
    }
    g_inited = true;
  }else{
    for (auto& tr : g_tracks) tr.ekf.predict(dt);
  }

  // 关联
  std::vector<int> trk2meas, meas2trk;
  associateNN(meas, trk2meas, meas2trk);

  // 更新匹配到的 track
  std::vector<char> updated(g_tracks.size(), 0);
  for (size_t t=0;t<g_tracks.size();++t){
    int m = (t<trk2meas.size()) ? trk2meas[t] : -1;
    if (m < 0) continue;

    auto& tr = g_tracks[t];
    auto& mm = meas[m];

    tr.ekf.update_pos_yaw_shape(
      mm.zpos,
      mm.have_yaw,  mm.zyaw,
      mm.have_shape,mm.zl, mm.zw,
      mm.Rpos, mm.Ryaw, mm.Rl, mm.Rw
    );
    tr.lastBBox = mm.visBox;
    tr.age++; tr.hits++; tr.misses=0;
    updated[t]=1;

    // 静止判定辅助：保存差分速度
    Vector2d pos_now(tr.ekf.x(0), tr.ekf.x(1));
    double v_state = std::fabs(tr.ekf.x(2));
    double v_diff = 0.0;
    if (tr.last_pos_valid){
      v_diff = (pos_now - tr.last_pos).norm() / std::max(1e-3, dt);
    }
    tr.last_pos = pos_now; tr.last_pos_valid = true;

    // 速度窗口：融合状态速度与差分速度
    double v_fused = 0.5*v_state + 0.5*v_diff;
    tr.v_hist.push_back(v_fused);
    while ((int)tr.v_hist.size() > kStaticWin) tr.v_hist.pop_back();
  }

  // 未匹配 track 记 miss，并更新差分速度（仅状态预测）
  for (size_t t=0;t<g_tracks.size();++t){
    if (updated[t]) continue;
    auto& tr = g_tracks[t];
    tr.age++; tr.misses++;

    Vector2d pos_now(tr.ekf.x(0), tr.ekf.x(1));
    double v_state = std::fabs(tr.ekf.x(2));
    double v_diff = 0.0;
    if (tr.last_pos_valid){
      v_diff = (pos_now - tr.last_pos).norm() / std::max(1e-3, dt);
    }
    tr.last_pos = pos_now; tr.last_pos_valid = true;

    double v_fused = 0.5*v_state + 0.5*v_diff;
    tr.v_hist.push_back(v_fused);
    while ((int)tr.v_hist.size() > kStaticWin) tr.v_hist.pop_back();
  }

  // 为未匹配量测新建 track
  for (size_t m=0;m<meas.size();++m){
    if (meas2trk[m] >= 0) continue;
    auto& mm = meas[m];
    Track tr;
    double v0=0.2, yaw0=0.0, w0=0.0, l0=1.0, w0s=0.5;
    if (mm.have_yaw) yaw0 = mm.zyaw;
    if (mm.have_shape){ l0=mm.zl; w0s=mm.zw; }
    tr.ekf.init(mm.zpos, v0, yaw0, w0, l0, w0s);
    tr.lastBBox = mm.visBox;
    tr.id = g_next_id++;
    tr.age=1; tr.hits=1; tr.misses=0;
    tr.last_pos = mm.zpos; tr.last_pos_valid = true;
    tr.v_hist.clear(); tr.v_hist.push_back(v0);
    g_tracks.push_back(std::move(tr));
  }

  // 删除长期未命中的 track
  g_tracks.erase(std::remove_if(g_tracks.begin(), g_tracks.end(),
               [](const Track& tr){ return tr.misses > kMaxMiss; }),
               g_tracks.end());

  // 静止判定、可视标记
  for (auto& tr : g_tracks){
    double vmean = 0.0;
    if (!tr.v_hist.empty()){
      for (double v: tr.v_hist) vmean += v;
      vmean /= tr.v_hist.size();
    }else{
      vmean = std::fabs(tr.ekf.x(2));
    }
    tr.isStatic = (vmean < kStaticVTh);
    tr.isVis = (tr.lastBBox.size() >= 4);
  }

  // 输出
  targetPoints.reserve(g_tracks.size());
  targetVandYaw.reserve(g_tracks.size());
  trackManage.reserve(g_tracks.size());
  isStaticVec.reserve(g_tracks.size());
  isVisVec.reserve(g_tracks.size());

  for (auto& tr : g_tracks){
    PointXYZ p; p.x = tr.ekf.x(0); p.y = tr.ekf.x(1); p.z = -1.73/2.0;
    targetPoints.push_back(p);

    double v = tr.ekf.x(2);
    double yaw = wrapAngle(tr.ekf.x(3));
    targetVandYaw.push_back({v, yaw});

    int tm = 1;
    if (tr.hits >= kMinHitsStab) tm = 5;
    else tm = std::min(3, tr.hits);
    if (tr.misses > 0 && tm==5) tm = 5 + std::min(tr.misses, 5);
    trackManage.push_back(tm);

    isStaticVec.push_back(tr.isStatic);
    isVisVec.push_back(tr.isVis);
    if (tr.isVis) visBBs.push_back(tr.lastBBox);

    ROS_INFO("[trk id=%zu] v=%.2f w=%.2f yaw=%.2f l=%.2f w=%.2f static=%d",
             tr.id, tr.ekf.x(2), tr.ekf.x(4), tr.ekf.x(3),
             tr.ekf.x(5), tr.ekf.x(6), tr.isStatic?1:0);
  }
}

#endif