#include "object_tracking/ukf.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <ros/ros.h>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::vector;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline void NormalizeAngle(double& a) {
  while (a >  M_PI) a -= 2.*M_PI;
  while (a < -M_PI) a += 2.*M_PI;
}

UKF::UKF() {
  // 仅使用 LiDAR
  is_initialized_ = false;
  time_us_ = 0.0;

  // 状态维度： [px, py, v, yaw, yawd]
  n_x_   = 5;
  n_aug_ = 7;

  lambda_     = 3 - n_x_;
  lambda_aug_ = 3 - n_aug_;

  // 过程噪声（可按场景微调）
  std_a_cv_      = 2.0;
  std_a_ctrv_    = 2.0;
  std_a_rm_      = 3.0;
  std_cv_yawdd_  = 2.0;
  std_ctrv_yawdd_= 2.0;
  std_rm_yawdd_  = 3.0;

  // LiDAR 量测噪声
  std_laspx_ = 0.15;
  std_laspy_ = 0.15;

  // 模式转移矩阵（行：上一模式 -> 列：当前模式）
  p1_ = {0.90, 0.05, 0.05}; // CV   -> [CV, CTRV, RM]
  p2_ = {0.05, 0.90, 0.05}; // CTRV -> [...]
  p3_ = {0.05, 0.05, 0.90}; // RM   -> [...]

  // 初始模式概率
  modeProbCV_ = modeProbCTRV_ = modeProbRM_ = 1.0/3.0;

  // sigma 点预测矩阵
  Xsig_pred_cv_   = MatrixXd(n_x_, 2*n_aug_+1);
  Xsig_pred_ctrv_ = MatrixXd(n_x_, 2*n_aug_+1);
  Xsig_pred_rm_   = MatrixXd(n_x_, 2*n_aug_+1);

  // 权重
  weights_ = VectorXd(2*n_aug_+1);
  // 其他成员在 Initialize 内完成

  // 量测缓存
  zPredCVl_   = VectorXd(2);
  zPredCTRVl_ = VectorXd(2);
  zPredRMl_   = VectorXd(2);

  lS_cv_   = MatrixXd(2,2);
  lS_ctrv_ = MatrixXd(2,2);
  lS_rm_   = MatrixXd(2,2);

  K_cv_    = MatrixXd(5,2);
  K_ctrv_  = MatrixXd(5,2);
  K_rm_    = MatrixXd(5,2);

  // 目标属性/可视化
  lifetime_ = 0;
  isStatic_ = false;
  isVisBB_  = false;
  bestYaw_  = 0.0;
  bb_yaw_   = 0.0;
  bb_area_  = 0.0;

  initMeas_ = VectorXd(2);
  distFromInit_ = 0.0;

  modeMatchProbCV2CV_ = modeMatchProbCTRV2CV_ = modeMatchProbRM2CV_ = 0;
  modeMatchProbCV2CTRV_ = modeMatchProbCTRV2CTRV_ = modeMatchProbRM2CTRV_ = 0;
  modeMatchProbCV2RM_ = modeMatchProbCTRV2RM_ = modeMatchProbRM2RM_ = 0;
}

UKF::~UKF(){}

void UKF::Initialize(VectorXd z, double timestamp_sec) {
  // 初始状态（速度/转率置零）
  x_merge_ = MatrixXd::Zero(5,1);
  x_merge_(0) = z(0);
  x_merge_(1) = z(1);
  x_merge_(2) = 0.0;
  x_merge_(3) = 0.0;
  x_merge_(4) = 0.1;

  // 初始协方差
  P_merge_ = MatrixXd::Zero(5,5);
  P_merge_(0,0) = 0.5;
  P_merge_(1,1) = 0.5;
  P_merge_(2,2) = 3.0;
  P_merge_(3,3) = 10.0;
  P_merge_(4,4) = 1.0;

  // 增广 sigma 点权重
  weights_(0) = lambda_aug_ / (lambda_aug_ + n_aug_);
  for (int i = 1; i < 2*n_aug_+1; ++i) {
    weights_(i) = 0.5 / (n_aug_ + lambda_aug_);
  }

  time_us_ = timestamp_sec;

  // 各模型状态/协方差初始化一致
  x_cv_   = x_ctrv_   = x_rm_   = x_merge_;
  P_cv_   = P_ctrv_   = P_rm_   = P_merge_;

  // 初始化 LiDAR 量测预测协方差（单位阵）
  lS_cv_   << 1,0,0,1;
  lS_ctrv_ << 1,0,0,1;
  lS_rm_   << 1,0,0,1;

  // 量测预测初值
  zPredCVl_   = z;
  zPredCTRVl_ = z;
  zPredRMl_   = z;

  velo_history_.clear();
  lifetime_ = 0;
  isStatic_ = false;
  is_initialized_ = true;

  initMeas_ = z;
  distFromInit_ = 0.0;
}

void UKF::UpdateModeProb(const std::vector<double>& lambdaVec) {
  // 先验 mu_bar = Π^T * mu_prev
  double mu_bar_CV   = p1_[0]*modeProbCV_ + p2_[0]*modeProbCTRV_ + p3_[0]*modeProbRM_;
  double mu_bar_CTRV = p1_[1]*modeProbCV_ + p2_[1]*modeProbCTRV_ + p3_[1]*modeProbRM_;
  double mu_bar_RM   = p1_[2]*modeProbCV_ + p2_[2]*modeProbCTRV_ + p3_[2]*modeProbRM_;

  const double lCV   = (lambdaVec.size()>0 ? lambdaVec[0] : 1.0);
  const double lCTRV = (lambdaVec.size()>1 ? lambdaVec[1] : 1.0);
  const double lRM   = (lambdaVec.size()>2 ? lambdaVec[2] : 1.0);

  double numCV   = lCV   * mu_bar_CV;
  double numCTRV = lCTRV * mu_bar_CTRV;
  double numRM   = lRM   * mu_bar_RM;

  const double eps = 1e-12;
  double den = std::max(eps, numCV + numCTRV + numRM);

  double pCV   = numCV   / den;
  double pCTRV = numCTRV / den;
  double pRM   = numRM   / den;

  // floor 防止模式饿死
  const double floor_prob = 1e-4;
  pCV   = std::max(floor_prob, pCV);
  pCTRV = std::max(floor_prob, pCTRV);
  pRM   = std::max(floor_prob, pRM);

  double s = pCV + pCTRV + pRM;
  modeProbCV_   = pCV   / s;
  modeProbCTRV_ = pCTRV / s;
  modeProbRM_   = pRM   / s;

  if (!lambdaVec.empty()) {
    const double l0 = lambdaVec.size() > 0 ? lambdaVec[0] : 1.0;
    const double l1 = lambdaVec.size() > 1 ? lambdaVec[1] : 1.0;
    const double l2 = lambdaVec.size() > 2 ? lambdaVec[2] : 1.0;
    ROS_DEBUG_STREAM("IMM(UpdateModeProb): lambda=[" << l0 << "," << l1 << "," << l2 << "] "
                     << "post=[CV:"   << modeProbCV_
                     << ", CTRV:"     << modeProbCTRV_
                     << ", RM:"       << modeProbRM_ << "]");
  }
}

void UKF::MergeEstimationAndCovariance() {
  // 线性分量凸组合
  x_merge_ = modeProbCV_*x_cv_ + modeProbCTRV_*x_ctrv_ + modeProbRM_*x_rm_;

  // yaw 用圆均值
  auto circMean = [](double w1,double a1,double w2,double a2,double w3,double a3){
    double s = w1*std::sin(a1) + w2*std::sin(a2) + w3*std::sin(a3);
    double c = w1*std::cos(a1) + w2*std::cos(a2) + w3*std::cos(a3);
    double ang = std::atan2(s, c);
    return ang;
  };
  double yaw = circMean(modeProbCV_, x_cv_(3),
                        modeProbCTRV_, x_ctrv_(3),
                        modeProbRM_, x_rm_(3));
  NormalizeAngle(yaw);
  x_merge_(3) = yaw;

  // 协方差融合
  MatrixXd e_cv   = (x_cv_   - x_merge_);
  MatrixXd e_ctrv = (x_ctrv_ - x_merge_);
  MatrixXd e_rm   = (x_rm_   - x_merge_);
  P_merge_ = modeProbCV_  *(P_cv_   + e_cv  *e_cv .transpose()) +
             modeProbCTRV_*(P_ctrv_ + e_ctrv*e_ctrv.transpose())+
             modeProbRM_  *(P_rm_   + e_rm  *e_rm.transpose());
  // 对称化
  P_merge_ = 0.5 * (P_merge_ + P_merge_.transpose());
}

void UKF::MixingProbability() {
  // 归一化分母（每一列的先验）
  double sumProb1 = modeProbCV_*p1_[0] + modeProbCTRV_*p2_[0] + modeProbRM_*p3_[0];
  double sumProb2 = modeProbCV_*p1_[1] + modeProbCTRV_*p2_[1] + modeProbRM_*p3_[1];
  double sumProb3 = modeProbCV_*p1_[2] + modeProbCTRV_*p2_[2] + modeProbRM_*p3_[2];
  if (sumProb1<=1e-12) sumProb1=1e-12;
  if (sumProb2<=1e-12) sumProb2=1e-12;
  if (sumProb3<=1e-12) sumProb3=1e-12;

  modeMatchProbCV2CV_     = modeProbCV_   * p1_[0] / sumProb1;
  modeMatchProbCTRV2CV_   = modeProbCTRV_ * p2_[0] / sumProb1;
  modeMatchProbRM2CV_     = modeProbRM_   * p3_[0] / sumProb1;

  modeMatchProbCV2CTRV_   = modeProbCV_   * p1_[1] / sumProb2;
  modeMatchProbCTRV2CTRV_ = modeProbCTRV_ * p2_[1] / sumProb2;
  modeMatchProbRM2CTRV_   = modeProbRM_   * p3_[1] / sumProb2;

  modeMatchProbCV2RM_     = modeProbCV_   * p1_[2] / sumProb3;
  modeMatchProbCTRV2RM_   = modeProbCTRV_ * p2_[2] / sumProb3;
  modeMatchProbRM2RM_     = modeProbRM_   * p3_[2] / sumProb3;
}

void UKF::Interaction() {
  MatrixXd x_pre_cv   = x_cv_;
  MatrixXd x_pre_ctrv = x_ctrv_;
  MatrixXd x_pre_rm   = x_rm_;
  MatrixXd P_pre_cv   = P_cv_;
  MatrixXd P_pre_ctrv = P_ctrv_;
  MatrixXd P_pre_rm   = P_rm_;

  // 状态混合（包含 yaw；随后做角度归一）
  x_cv_   = modeMatchProbCV2CV_  * x_pre_cv
          + modeMatchProbCTRV2CV_* x_pre_ctrv
          + modeMatchProbRM2CV_  * x_pre_rm;

  x_ctrv_ = modeMatchProbCV2CTRV_  * x_pre_cv
          + modeMatchProbCTRV2CTRV_* x_pre_ctrv
          + modeMatchProbRM2CTRV_  * x_pre_rm;

  x_rm_   = modeMatchProbCV2RM_  * x_pre_cv
          + modeMatchProbCTRV2RM_* x_pre_ctrv
          + modeMatchProbRM2RM_  * x_pre_rm;

  NormalizeAngle(x_cv_(3));
  NormalizeAngle(x_ctrv_(3));
  NormalizeAngle(x_rm_(3));

  // 协方差混合
  P_cv_   = modeMatchProbCV2CV_    *(P_pre_cv   + (x_pre_cv   - x_cv_  )*(x_pre_cv   - x_cv_  ).transpose())
          + modeMatchProbCTRV2CV_  *(P_pre_ctrv + (x_pre_ctrv - x_cv_  )*(x_pre_ctrv - x_cv_  ).transpose())
          + modeMatchProbRM2CV_    *(P_pre_rm   + (x_pre_rm   - x_cv_  )*(x_pre_rm   - x_cv_  ).transpose());

  P_ctrv_ = modeMatchProbCV2CTRV_  *(P_pre_cv   + (x_pre_cv   - x_ctrv_)*(x_pre_cv   - x_ctrv_).transpose())
          + modeMatchProbCTRV2CTRV_*(P_pre_ctrv + (x_pre_ctrv - x_ctrv_)*(x_pre_ctrv - x_ctrv_).transpose())
          + modeMatchProbRM2CTRV_  *(P_pre_rm   + (x_pre_rm   - x_ctrv_)*(x_pre_rm   - x_ctrv_).transpose());

  P_rm_   = modeMatchProbCV2RM_    *(P_pre_cv   + (x_pre_cv   - x_rm_  )*(x_pre_cv   - x_rm_  ).transpose())
          + modeMatchProbCTRV2RM_  *(P_pre_ctrv + (x_pre_ctrv - x_rm_  )*(x_pre_ctrv - x_rm_  ).transpose())
          + modeMatchProbRM2RM_    *(P_pre_rm   + (x_pre_rm   - x_rm_  )*(x_pre_rm   - x_rm_  ).transpose());

  // 对称化
  P_cv_   = 0.5*(P_cv_  + P_cv_.transpose());
  P_ctrv_ = 0.5*(P_ctrv_+ P_ctrv_.transpose());
  P_rm_   = 0.5*(P_rm_  + P_rm_.transpose());
}

void UKF::ProcessIMMUKF(double dt) {
  MixingProbability();    // IMM Step-1
  Interaction();          // IMM Step-2

  // 三模型并行预测
  Prediction(dt, 0);
  Prediction(dt, 1);
  Prediction(dt, 2);

  // 三模型 LiDAR 更新：仅计算 z_pred/S/K，真正的状态/协方差更新在 JPDA 中完成
  UpdateLidar(0);
  UpdateLidar(1);
  UpdateLidar(2);
}

void UKF::PostProcessIMMUKF(vector<double> lambdaVec) {
  UpdateModeProb(lambdaVec);     // IMM Step-3
  MergeEstimationAndCovariance();// IMM Step-4
}

void UKF::Ctrv(double p_x, double p_y, double v, double yaw, double yawd,
               double nu_a, double nu_yawdd, double delta_t, vector<double>& state) {
  double px_p, py_p;

  if (std::fabs(yawd) > 1e-3) {
    px_p = p_x + v / yawd * (std::sin(yaw + yawd * delta_t) - std::sin(yaw));
    py_p = p_y + v / yawd * (std::cos(yaw) - std::cos(yaw + yawd * delta_t));
  } else {
    px_p = p_x + v * delta_t * std::cos(yaw);
    py_p = p_y + v * delta_t * std::sin(yaw);
  }
  double v_p   = v;
  double yaw_p = yaw + yawd * delta_t;
  double yawd_p= yawd;

  // 噪声
  px_p += 0.5 * nu_a * delta_t * delta_t * std::cos(yaw);
  py_p += 0.5 * nu_a * delta_t * delta_t * std::sin(yaw);
  v_p  += nu_a * delta_t;

  yaw_p  += 0.5 * nu_yawdd * delta_t * delta_t;
  yawd_p +=       nu_yawdd * delta_t;

  state[0]=px_p; state[1]=py_p; state[2]=v_p; state[3]=yaw_p; state[4]=yawd_p;
}

void UKF::Cv(double p_x, double p_y, double v, double yaw, double yawd,
             double nu_a, double nu_yawdd, double delta_t, vector<double>& state) {
  double px_p = p_x + v * std::cos(yaw) * delta_t;
  double py_p = p_y + v * std::sin(yaw) * delta_t;

  double v_p   = v;
  double yaw_p = yaw;
  double yawd_p= yawd;

  px_p += 0.5 * nu_a * delta_t * delta_t * std::cos(yaw);
  py_p += 0.5 * nu_a * delta_t * delta_t * std::sin(yaw);
  v_p  +=       nu_a * delta_t;

  yaw_p  += 0.5 * nu_yawdd * delta_t * delta_t;
  yawd_p +=       nu_yawdd * delta_t;

  state[0]=px_p; state[1]=py_p; state[2]=v_p; state[3]=yaw_p; state[4]=yawd_p;
}

void UKF::randomMotion(double p_x, double p_y, double v, double yaw, double yawd,
                       double /*nu_a*/, double /*nu_yawdd*/, double /*delta_t*/, vector<double>& state) {
  state[0]=p_x; state[1]=p_y; state[2]=v; state[3]=yaw; state[4]=yawd;
}

void UKF::Prediction(double delta_t, int modelInd) {
  double std_yawdd = 0.0, std_a = 0.0;

  MatrixXd x (5,1);
  MatrixXd P (5,5);
  MatrixXd Xsig_pred (n_x_, 2*n_aug_+1);

  if (modelInd==0) {
    x = x_cv_;   P = P_cv_;   Xsig_pred = Xsig_pred_cv_;
    std_yawdd = std_cv_yawdd_;   std_a = std_a_cv_;
  } else if (modelInd==1) {
    x = x_ctrv_; P = P_ctrv_; Xsig_pred = Xsig_pred_ctrv_;
    std_yawdd = std_ctrv_yawdd_; std_a = std_a_ctrv_;
  } else {
    x = x_rm_;   P = P_rm_;   Xsig_pred = Xsig_pred_rm_;
    std_yawdd = std_rm_yawdd_;   std_a = std_a_rm_;
  }

  // 增广
  VectorXd x_aug(n_aug_);
  MatrixXd P_aug(n_aug_, n_aug_);
  MatrixXd Xsig_aug(n_aug_, 2*n_aug_+1);

  x_aug.head(5) = x;
  x_aug(5) = 0.0;
  x_aug(6) = 0.0;

  P_aug.setZero();
  P_aug.topLeftCorner(5,5) = P;
  P_aug(5,5) = std_a*std_a;
  P_aug(6,6) = std_yawdd*std_yawdd;

  MatrixXd L = P_aug.llt().matrixL();

  Xsig_aug.col(0) = x_aug;
  const double c = std::sqrt(lambda_aug_ + n_aug_);
  for (int i=0;i<n_aug_;++i) {
    Xsig_aug.col(i+1)        = x_aug + c * L.col(i);
    Xsig_aug.col(i+1+n_aug_) = x_aug - c * L.col(i);
  }

  // 传播
  for (int i=0;i<2*n_aug_+1;++i) {
    double p_x      = Xsig_aug(0,i);
    double p_y      = Xsig_aug(1,i);
    double v        = Xsig_aug(2,i);
    double yaw      = Xsig_aug(3,i);
    double yawd     = Xsig_aug(4,i);
    double nu_a     = Xsig_aug(5,i);
    double nu_yawdd = Xsig_aug(6,i);

    vector<double> state(5);
    if (modelInd==0)       Cv(p_x,p_y,v,yaw,yawd,nu_a,nu_yawdd,delta_t,state);
    else if (modelInd==1)  Ctrv(p_x,p_y,v,yaw,yawd,nu_a,nu_yawdd,delta_t,state);
    else                   randomMotion(p_x,p_y,v,yaw,yawd,nu_a,nu_yawdd,delta_t,state);

    Xsig_pred(0,i)=state[0];
    Xsig_pred(1,i)=state[1];
    Xsig_pred(2,i)=state[2];
    Xsig_pred(3,i)=state[3];
    Xsig_pred(4,i)=state[4];
  }

  // 均值/协方差
  x.setZero();
  for (int i=0;i<2*n_aug_+1;++i) x += weights_(i)*Xsig_pred.col(i);
  NormalizeAngle(x(3));

  P.setZero();
  for (int i=0;i<2*n_aug_+1;++i) {
    VectorXd x_diff = Xsig_pred.col(i)-x;
    NormalizeAngle(x_diff(3));
    P += weights_(i)*x_diff*x_diff.transpose();
  }
  // 对称化
  P = 0.5*(P + P.transpose());

  if (modelInd==0) {
    x_cv_ = x; P_cv_ = P; Xsig_pred_cv_ = Xsig_pred;
  } else if (modelInd==1) {
    x_ctrv_ = x; P_ctrv_ = P; Xsig_pred_ctrv_ = Xsig_pred;
  } else {
    x_rm_ = x; P_rm_ = P; Xsig_pred_rm_ = Xsig_pred;
  }
}

void UKF::UpdateLidar(int modelInd) {
  // 取对应模型
  VectorXd x = (modelInd==0? x_cv_ : (modelInd==1? x_ctrv_ : x_rm_));
  MatrixXd P = (modelInd==0? P_cv_ : (modelInd==1? P_ctrv_ : P_rm_));
  MatrixXd Xsig_pred = (modelInd==0? Xsig_pred_cv_ : (modelInd==1? Xsig_pred_ctrv_ : Xsig_pred_rm_));

  const int n_z = 2;
  MatrixXd Zsig(n_z, 2*n_aug_+1);

  // 量测模型：z = [px, py]
  for (int i=0;i<2*n_aug_+1;++i) {
    Zsig(0,i)=Xsig_pred(0,i);
    Zsig(1,i)=Xsig_pred(1,i);
  }

  // z_pred
  VectorXd z_pred = VectorXd::Zero(n_z);
  for (int i=0;i<2*n_aug_+1;++i) z_pred += weights_(i)*Zsig.col(i);

  // S
  MatrixXd S = MatrixXd::Zero(n_z,n_z);
  for (int i=0;i<2*n_aug_+1;++i) {
    VectorXd z_diff = Zsig.col(i)-z_pred;
    S += weights_(i)*z_diff*z_diff.transpose();
  }
  MatrixXd R = MatrixXd::Zero(n_z,n_z);
  R(0,0) = std_laspx_*std_laspx_;
  R(1,1) = std_laspy_*std_laspy_;
  S += R;
  S = 0.5*(S + S.transpose());

  // Tc
  MatrixXd Tc = MatrixXd::Zero(n_x_, n_z);
  for (int i=0;i<2*n_aug_+1;++i) {
    VectorXd z_diff = Zsig.col(i)-z_pred;
    VectorXd x_diff = Xsig_pred.col(i)-x;
    NormalizeAngle(x_diff(3));
    Tc += weights_(i)*x_diff*z_diff.transpose();
  }

  // K = Tc * S^{-1}
  Eigen::LDLT<MatrixXd> ldltS(S);
  MatrixXd K = Tc * ldltS.solve(MatrixXd::Identity(n_z,n_z));

  // 缓存到各模型（JPDA 外部使用 K/S/z_pred 做加权更新）
  if (modelInd==0) { zPredCVl_   = z_pred; lS_cv_   = S; K_cv_   = K; }
  else if (modelInd==1){ zPredCTRVl_ = z_pred; lS_ctrv_ = S; K_ctrv_ = K; }
  else { zPredRMl_   = z_pred; lS_rm_   = S; K_rm_   = K; }
}
