// imm_ukf_jpda.cpp (ego-静止版)
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <limits>
#include <algorithm>
#include <ros/ros.h>


#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "object_tracking/ukf.h"
#include "object_tracking/imm_ukf_jpda.h"

using namespace std;
using namespace Eigen;
using namespace pcl;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double last_frame_stamp = 0.0;

// ===== 全局/静态状态（本文件内部使用） =====
static bool   init_      = false;
static double timestamp_ = 0.0;   // 秒

// JPDA/闸门参数
static const double gammaG_ = 9.21;  // ~99% (2自由度)
static const double pG_     = 0.99;
static const double pD_     = 0.9;

// bbox 关联/可视化相关参数
static const double distanceThres_     = 99.0;
static const int    lifeTimeThres_     = 3;
static const double bbYawChangeThres_  = 0.2;
static const double bbAreaChangeThres_ = 0.5;

// 跟踪容器
static vector<UKF> targets_;
static vector<int> trackNumVec_;  // 1/2/3建立，5稳定，>5衰减，0丢失

// ==== 工具函数 ====
static inline void NormalizeAngle(double& a) {
  while (a >  M_PI) a -= 2. * M_PI;
  while (a < -M_PI) a += 2. * M_PI;
}

// ====== BBox 几何 =======
static VectorXd getCpFromBbox(const PointCloud<PointXYZ>& bBox) {
  PointXYZ p1 = bBox[0], p2 = bBox[1], p3 = bBox[2], p4 = bBox[3];
  double S1 = ((p4.x - p2.x) * (p1.y - p2.y) - (p4.y - p2.y) * (p1.x - p2.x)) / 2.0;
  double S2 = ((p4.x - p2.x) * (p2.y - p3.y) - (p4.y - p2.y) * (p2.x - p3.x)) / 2.0;
  double cx = p1.x + (p3.x - p1.x) * S1 / (S1 + S2);
  double cy = p1.y + (p3.y - p1.y) * S1 / (S1 + S2);
  VectorXd cp(2); cp << cx, cy; return cp;
}

static double getBboxArea(const PointCloud<PointXYZ>& bBox) {
  PointXYZ p1 = bBox[0], p2 = bBox[1], p3 = bBox[2], p4 = bBox[3];
  double tri1 = 0.5 * std::abs((p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y));
  double tri2 = 0.5 * std::abs((p1.x - p4.x) * (p3.y - p4.y) - (p3.x - p4.x) * (p1.y - p4.y));
  return tri1 + tri2;
}

static double getBBoxYaw(const UKF& target) {
  PointCloud<PointXYZ> bBox = target.BBox_;
  if (bBox.size() < 4) return target.x_merge_(3);
  PointXYZ p1 = bBox[0], p2 = bBox[1], p3 = bBox[2];
  double dist1 = std::hypot(p1.x - p2.x, p1.y - p2.y);
  double dist2 = std::hypot(p3.x - p2.x, p3.y - p2.y);
  double yaw   = (dist1 > dist2)
                 ? std::atan2(p1.y - p2.y, p1.x - p2.x)
                 : std::atan2(p3.y - p2.y, p3.x - p2.x);
  double ukfYaw = target.x_merge_(3);
  double diffYaw = std::abs(yaw - ukfYaw);
  if (diffYaw < M_PI * 0.5) return yaw;
  yaw += M_PI; NormalizeAngle(yaw); return yaw;
}

static void updateBoxYaw(UKF& target, const VectorXd& cp, double dYaw, bool isVis) {
  for (size_t i = 0; i < (isVis ? target.BBox_.size() : target.bestBBox_.size()); ++i) {
    double preX = (isVis ? target.BBox_[i].x : target.bestBBox_[i].x);
    double preY = (isVis ? target.BBox_[i].y : target.bestBBox_[i].y);
    double nx = std::cos(dYaw) * (preX - cp(0)) - std::sin(dYaw) * (preY - cp(1)) + cp(0);
    double ny = std::sin(dYaw) * (preX - cp(0)) + std::cos(dYaw) * (preY - cp(1)) + cp(1);
    if (isVis) { target.BBox_[i].x = nx; target.BBox_[i].y = ny; }
    else       { target.bestBBox_[i].x = nx; target.bestBBox_[i].y = ny; }
  }
}

// ====== 量测闸门 =======
static void findMaxZandS(const UKF& target, VectorXd& maxDetZ, MatrixXd& maxDetS) {
  double cv_det   = target.lS_cv_.determinant();
  double ctrv_det = target.lS_ctrv_.determinant();
  double rm_det   = target.lS_rm_.determinant();

  if (cv_det > ctrv_det) {
    if (cv_det > rm_det) { maxDetZ = target.zPredCVl_;   maxDetS = target.lS_cv_;   }
    else                 { maxDetZ = target.zPredRMl_;   maxDetS = target.lS_rm_;   }
  } else {
    if (ctrv_det > rm_det){ maxDetZ = target.zPredCTRVl_; maxDetS = target.lS_ctrv_; }
    else                  { maxDetZ = target.zPredRMl_;   maxDetS = target.lS_rm_;   }
  }
}

// 关联门 &（可选）second-init
static void measurementValidation(const vector<vector<double>>& trackPoints,
                                  UKF& target, bool secondInit,
                                  const VectorXd& maxDetZ, const MatrixXd& maxDetS,
                                  vector<VectorXd>& measVec, vector<VectorXd>& bboxVec,
                                  vector<int>& matchingVec) {
  bool     secondInitDone = false;
  double   smallestNIS    = 1e18;
  VectorXd smallestMeas(2);

  Eigen::LDLT<MatrixXd> ldltS(maxDetS);

  for (size_t i = 0; i < trackPoints.size(); ++i) {
    if (trackPoints[i].size() < 10) continue;

    double x = trackPoints[i][0];
    double y = trackPoints[i][1];
    VectorXd meas(2); meas << x, y;

    VectorXd bbox(10);
    for (int k = 0; k < 10; ++k) bbox(k) = trackPoints[i][k];

    VectorXd diff = meas - maxDetZ;
    double nis = diff.transpose() * ldltS.solve(diff);
    ROS_DEBUG_STREAM("gate test: z=(" << x << "," << y
                  << ") NIS=" << nis
                  << " gate=" << (nis < gammaG_));

    if (nis < gammaG_) {
      if (matchingVec[i] == 0) target.lifetime_++;
      if (secondInit) {
        if (nis < smallestNIS) {
          smallestNIS  = nis;
          smallestMeas = meas;
          matchingVec[i] = 1;
          secondInitDone = true;
        }
      } else {
        measVec.push_back(meas);
        bboxVec.push_back(bbox);
        matchingVec[i] = 1;
      }
    }
  }

  if (secondInitDone) measVec.push_back(smallestMeas);
}

// ====== PDA 与 IMM 似然 =======
static void filterPDA(UKF& target, const vector<VectorXd>& measVec, vector<double>& lambdaVec) {
  const int numMeas = static_cast<int>(measVec.size());

  // 未检测/杂波项系数（工程近似）
  double b = 2 * numMeas * (1 - pD_ * pG_) / (gammaG_ * pD_);

  double eCVSum = 0.0, eCTRVSum = 0.0, eRMSum = 0.0;
  vector<double>   eCvVec, eCtrvVec, eRmVec;
  vector<VectorXd> diffCVVec, diffCTRVVec, diffRMVec;

  Eigen::LDLT<MatrixXd> ldltScv(target.lS_cv_);
  Eigen::LDLT<MatrixXd> ldltSs (target.lS_ctrv_);
  Eigen::LDLT<MatrixXd> ldltSrm(target.lS_rm_);

  for (int i = 0; i < numMeas; ++i) {
    VectorXd diffCV   = measVec[i] - target.zPredCVl_;
    VectorXd diffCTRV = measVec[i] - target.zPredCTRVl_;
    VectorXd diffRM   = measVec[i] - target.zPredRMl_;
    diffCVVec.push_back(diffCV);
    diffCTRVVec.push_back(diffCTRV);
    diffRMVec.push_back(diffRM);

    double eCV   = std::exp(-0.5 * diffCV.transpose()   * ldltScv.solve(diffCV));
    double eCTRV = std::exp(-0.5 * diffCTRV.transpose() * ldltSs .solve(diffCTRV));
    double eRM   = std::exp(-0.5 * diffRM.transpose()   * ldltSrm.solve(diffRM));
    eCvVec.push_back(eCV);    eCVSum   += eCV;
    eCtrvVec.push_back(eCTRV); eCTRVSum += eCTRV;
    eRmVec.push_back(eRM);    eRMSum   += eRM;
  }

  double betaCVZero   = (numMeas > 0) ? b / (b + eCVSum)   : 1.0;
  double betaCTRVZero = (numMeas > 0) ? b / (b + eCTRVSum) : 1.0;
  double betaRMZero   = (numMeas > 0) ? b / (b + eRMSum)   : 1.0;

  ROS_DEBUG_STREAM("PDA: m="<<numMeas
  <<" beta0[CV,CTRV,RM]=["<<betaCVZero<<","<<betaCTRVZero<<","<<betaRMZero<<"]"
  <<" sum_e=["<<eCVSum<<","<<eCTRVSum<<","<<eRMSum<<"]");


  vector<double> betaCV, betaCTRV, betaRM;
  if (numMeas > 0) {
    for (int i = 0; i < numMeas; ++i) {
      betaCV  .push_back(eCvVec[i]   / (b + eCVSum));
      betaCTRV.push_back(eCtrvVec[i] / (b + eCTRVSum));
      betaRM  .push_back(eRmVec[i]   / (b + eRMSum));
    }
  }

  VectorXd sigmaXcv(2);   sigmaXcv.setZero();
  VectorXd sigmaXctrv(2); sigmaXctrv.setZero();
  VectorXd sigmaXrm(2);   sigmaXrm.setZero();
  for (int i = 0; i < numMeas; ++i) {
    sigmaXcv   += betaCV[i]   * diffCVVec[i];
    sigmaXctrv += betaCTRV[i] * diffCTRVVec[i];
    sigmaXrm   += betaRM[i]   * diffRMVec[i];
  }

  MatrixXd sigmaPcv(2,2);   sigmaPcv.setZero();
  MatrixXd sigmaPctrv(2,2); sigmaPctrv.setZero();
  MatrixXd sigmaPrm(2,2);   sigmaPrm.setZero();
  for (int i = 0; i < numMeas; ++i) {
    sigmaPcv   += (betaCV[i]   * diffCVVec[i]   * diffCVVec[i].transpose())   - sigmaXcv   * sigmaXcv.transpose();
    sigmaPctrv += (betaCTRV[i] * diffCTRVVec[i] * diffCTRVVec[i].transpose()) - sigmaXctrv * sigmaXctrv.transpose();
    sigmaPrm   += (betaRM[i]   * diffRMVec[i]   * diffRMVec[i].transpose())   - sigmaXrm   * sigmaXrm.transpose();
  }

  // PDA 更新
  target.x_cv_   = target.x_cv_   + target.K_cv_   * sigmaXcv;
  target.x_ctrv_ = target.x_ctrv_ + target.K_ctrv_ * sigmaXctrv;
  target.x_rm_   = target.x_rm_   + target.K_rm_   * sigmaXrm;
  NormalizeAngle(target.x_cv_(3));
  NormalizeAngle(target.x_ctrv_(3));
  NormalizeAngle(target.x_rm_(3));

  if (numMeas > 0) {
    target.P_cv_   = betaCVZero   * target.P_cv_   +
                     (1 - betaCVZero)   * (target.P_cv_   - target.K_cv_   * target.lS_cv_   * target.K_cv_.transpose())   +
                     target.K_cv_   * sigmaPcv   * target.K_cv_.transpose();

    target.P_ctrv_ = betaCTRVZero * target.P_ctrv_ +
                     (1 - betaCTRVZero) * (target.P_ctrv_ - target.K_ctrv_ * target.lS_ctrv_ * target.K_ctrv_.transpose()) +
                     target.K_ctrv_ * sigmaPctrv * target.K_ctrv_.transpose();

    target.P_rm_   = betaRMZero   * target.P_rm_   +
                     (1 - betaRMZero)   * (target.P_rm_   - target.K_rm_   * target.lS_rm_   * target.K_rm_.transpose())   +
                     target.K_rm_   * sigmaPrm   * target.K_rm_.transpose();
  } else {
    target.P_cv_   = target.P_cv_   - target.K_cv_   * target.lS_cv_   * target.K_cv_.transpose();
    target.P_ctrv_ = target.P_ctrv_ - target.K_ctrv_ * target.lS_ctrv_ * target.K_ctrv_.transpose();
    target.P_rm_   = target.P_rm_   - target.K_rm_   * target.lS_rm_   * target.K_rm_.transpose();
  }

  // IMM 似然（工程近似）
  VectorXd maxDetZ; MatrixXd maxDetS;
  findMaxZandS(target, maxDetZ, maxDetS);
  double detS = maxDetS.determinant();
  if (detS <= 0.0 || std::isnan(detS)) detS = 1e-6;
  double Vk = M_PI * gammaG_ * std::sqrt(detS); // 2D 面积

  double lambdaCV, lambdaCTRV, lambdaRM;
  auto safeDen = [](double d){ return std::sqrt(std::max(1e-12, d)); };

  if (numMeas > 0) {
    lambdaCV   = (1 - pG_*pD_) / std::pow(Vk, numMeas)
               + (pD_ / numMeas) * std::pow(Vk, 1 - numMeas)
               * (eCVSum   / (safeDen(2 * M_PI * target.lS_cv_.determinant())));
    lambdaCTRV = (1 - pG_*pD_) / std::pow(Vk, numMeas)
               + (pD_ / numMeas) * std::pow(Vk, 1 - numMeas)
               * (eCTRVSum / (safeDen(2 * M_PI * target.lS_ctrv_.determinant())));
    lambdaRM   = (1 - pG_*pD_) / std::pow(Vk, numMeas)
               + (pD_ / numMeas) * std::pow(Vk, 1 - numMeas)
               * (eRMSum   / (safeDen(2 * M_PI * target.lS_rm_.determinant())));
  } else {
    lambdaCV = lambdaCTRV = lambdaRM = (1 - pG_*pD_) / std::pow(Vk, numMeas);
  }

  lambdaVec.push_back(lambdaCV);
  lambdaVec.push_back(lambdaCTRV);
  lambdaVec.push_back(lambdaRM);
}

// 最近 bbox（按与目标预测位置的欧氏距离）
static void getNearestEuclidBBox(const UKF& target,
                                 const std::vector<Eigen::VectorXd>& bboxVec,
                                 std::vector<double>& bestBbox,
                                 double& bestDist)
{
  bestBbox.clear();
  bestDist = std::numeric_limits<double>::infinity();

  const double px = target.x_merge_(0);
  const double py = target.x_merge_(1);

  int bestIdx = -1;
  for (size_t i = 0; i < bboxVec.size(); ++i) {
    const auto& b = bboxVec[i];
    if (b.size() < 2) continue;         // 需要中心点 (x,y)
    const double mx = b(0);
    const double my = b(1);
    const double d  = std::hypot(px - mx, py - my);
    if (d < bestDist) { bestDist = d; bestIdx = static_cast<int>(i); }
  }

  if (bestIdx >= 0) {
    const auto& b = bboxVec[bestIdx];
    const int n = std::min<int>(10, b.size());  // 0..9: [cx,cy,x1,y1,x2,y2,x3,y3,x4,y4]
    for (int k = 0; k < n; ++k) bestBbox.push_back(b(k));
  }
}

static void updateBB(UKF& target) {
  if (!target.isVisBB_) return;

  if (target.bestBBox_.empty()) {
    target.bestBBox_ = target.BBox_;
    target.bestYaw_  = getBBoxYaw(target);
    return;
  }

  VectorXd cp     = getCpFromBbox(target.BBox_);
  VectorXd bestCP = getCpFromBbox(target.bestBBox_);
  VectorXd dtCP   = cp - bestCP;

  double area     = getBboxArea(target.BBox_);
  double bestArea = getBboxArea(target.bestBBox_);
  double deltaArea = area - bestArea;

  // 平移保持面积
  for (size_t i = 0; i < target.BBox_.size(); ++i) {
    target.BBox_[i].x = target.bestBBox_[i].x + dtCP(0);
    target.BBox_[i].y = target.bestBBox_[i].y + dtCP(1);
  }

  // 旋转（抑制抖动）
  double newYaw     = getBBoxYaw(target);
  double currentYaw = target.bestYaw_;
  double diffYaw    = newYaw - currentYaw;
  NormalizeAngle(diffYaw);

  if (std::abs(diffYaw) < bbYawChangeThres_) {
    bool isVis = true;  updateBoxYaw(target, cp, diffYaw, isVis);
    isVis = false;      updateBoxYaw(target, cp, diffYaw, isVis);
    target.bestYaw_ = newYaw;
  }

  if (deltaArea > 0 && deltaArea < bbAreaChangeThres_) {
    target.bestBBox_ = target.BBox_;
  }
}

// 简化的过分割合并（可选）
static double getIntersectCoef(double ax,double ay,double bx,double by,
                               double px,double py,double cpx,double cpy){
  return (((ax-bx)*(py - ay) + (ay - by)*(ax - px)) *
          ((ax - bx)*(cpy - ay) + (ay - by)*(ax - cpx)));
}

static void mergeOverSegmentation(vector<UKF>& targets) {
  for (size_t i = 0; i < targets.size(); ++i) {
    if (!targets[i].isVisBB_) continue;
    double v1x = targets[i].BBox_[0].x, v1y = targets[i].BBox_[0].y;
    double v2x = targets[i].BBox_[1].x, v2y = targets[i].BBox_[1].y;
    double v3x = targets[i].BBox_[2].x, v3y = targets[i].BBox_[2].y;
    double v4x = targets[i].BBox_[3].x, v4y = targets[i].BBox_[3].y;
    double cp1x = (v1x + v2x + v3x) / 3.0, cp1y = (v1y + v2y + v3y) / 3.0;
    double cp2x = (v1x + v4x + v3x) / 3.0, cp2y = (v1y + v4y + v3y) / 3.0;

    for (size_t j = 0; j < targets.size(); ++j) {
      if (i == j) continue;
      double px = targets[j].x_merge_(0), py = targets[j].x_merge_(1);
      double cross1 = getIntersectCoef(v1x,v1y,v2x,v2y,px,py,cp1x,cp1y);
      double cross2 = getIntersectCoef(v1x,v1y,v3x,v3y,px,py,cp1x,cp1y);
      double cross3 = getIntersectCoef(v3x,v3y,v2x,v2y,px,py,cp1x,cp1y);
      double cross4 = getIntersectCoef(v1x,v1y,v4x,v4y,px,py,cp2x,cp2y);
      double cross5 = getIntersectCoef(v1x,v1y,v3x,v3y,px,py,cp2x,cp2y);
      double cross6 = getIntersectCoef(v3x,v3y,v4x,v4y,px,py,cp2x,cp2y);
      if ((cross1>0 && cross2>0 && cross3>0) || (cross4>0 && cross5>0 && cross6>0)) {
        trackNumVec_[i] = 5;
        trackNumVec_[j] = 0;
      }
    }
  }
}

static void associateBB(int trackNum, const std::vector<Eigen::VectorXd>& bboxVec, UKF& target)
{
  if (bboxVec.empty()) return;

  // 仅对稳定 track（5）且寿命充足的做可视化绑定
  if (trackNum == 5 && target.lifetime_ > lifeTimeThres_) {
    std::vector<double> nearestBbox;
    double bestDist = 0.0;
    getNearestEuclidBBox(target, bboxVec, nearestBbox, bestDist);

    if (nearestBbox.size() == 10 && bestDist < distanceThres_) {
      pcl::PointCloud<pcl::PointXYZ> bbox;
      pcl::PointXYZ o;
      for (int i = 0; i < 2; ++i) {                 // 2层（底/顶）
        const double height = (i == 0) ? -1.73 : 0; // 仅用于可视化的 z
        // 四个角点（按照 [x1,y1,x2,y2,x3,y3,x4,y4]）
        o.x = nearestBbox[2]; o.y = nearestBbox[3]; o.z = height; bbox.push_back(o);
        o.x = nearestBbox[4]; o.y = nearestBbox[5]; o.z = height; bbox.push_back(o);
        o.x = nearestBbox[6]; o.y = nearestBbox[7]; o.z = height; bbox.push_back(o);
        o.x = nearestBbox[8]; o.y = nearestBbox[9]; o.z = height; bbox.push_back(o);
      }
      target.isVisBB_ = true;
      target.BBox_    = bbox;
    }
  }
}

// ============ 主流程 =============
void immUkfJpdaf(vector<PointCloud<PointXYZ>> bBoxes, double timestamp,
                 PointCloud<PointXYZ>& targetPoints,
                 vector<vector<double>>& targetVandYaw,
                 vector<int>& trackManage,
                 vector<bool>& isStaticVec,
                 vector<bool>& isVisVec,
                 vector<PointCloud<PointXYZ>>& visBBs)
{
  // 将输入 bbox 转为中心点 + 10 维（中心+四角）
  vector<vector<double>> trackPoints;
  trackPoints.reserve(bBoxes.size());
  for (size_t i = 0; i < bBoxes.size(); ++i) {
    if (bBoxes[i].size() < 4) continue; // 需要至少底层四点
    PointXYZ p1 = bBoxes[i][0], p2 = bBoxes[i][1], p3 = bBoxes[i][2], p4 = bBoxes[i][3];
    VectorXd cp = getCpFromBbox(bBoxes[i]);
    vector<double> point;
    point.reserve(10);
    point.push_back(cp(0)); point.push_back(cp(1));
    point.push_back(p1.x);  point.push_back(p1.y);
    point.push_back(p2.x);  point.push_back(p2.y);
    point.push_back(p3.x);  point.push_back(p3.y);
    point.push_back(p4.x);  point.push_back(p4.y);
    trackPoints.push_back(point);
  }

  if (!init_) {
    for (size_t i = 0; i < trackPoints.size(); ++i) {
      double px = trackPoints[i][0];
      double py = trackPoints[i][1];
      VectorXd initMeas(2); initMeas << px, py;
      UKF ukf; ukf.Initialize(initMeas, timestamp);
      targets_.push_back(ukf);
      trackNumVec_.push_back(1);
    }
    timestamp_  = timestamp;
    trackManage = trackNumVec_;
    init_ = true;
    return;
  }

  // 计算 dt（秒）
  // double dt = (timestamp - timestamp_);
  // timestamp_ = timestamp;
  // * 时间维度有问题？
  double dt = timestamp - timestamp_;
  if (dt <= 0 || dt > 0.2) {              // 0.2s 可按你的帧率调
    ROS_WARN_STREAM("bad dt=" << dt << ", skip or clamp");
    dt = std::max(1e-2, std::min(dt, 0.1)); // 夹成 [0.01, 0.1] 秒
    // 或者直接 return; 看你数据是否会乱序
  }
  
  timestamp_ = timestamp;

  vector<int> matchingVec(trackPoints.size(), 0);

  // 对每个目标运行 IMM-UKF-PDA
  for (size_t i = 0; i < targets_.size(); ++i) {
    targets_[i].isVisBB_ = false;
    if (trackNumVec_[i] == 0) continue;

    if (targets_[i].P_merge_.determinant() > 1e6 || targets_[i].P_merge_(4,4) > 1e6) {
      trackNumVec_[i] = 0; continue;
    }

    VectorXd maxDetZ; MatrixXd maxDetS;
    vector<VectorXd> measVec; vector<VectorXd> bboxVec;
    vector<double> lambdaVec;

    targets_[i].ProcessIMMUKF(dt);

    findMaxZandS(targets_[i], maxDetZ, maxDetS);
    maxDetS = 4.0 * maxDetS; // 预闸门更宽松
    double detS = maxDetS.determinant();
    if (std::isnan(detS) || detS <= 0.0 || detS > 1e6) { trackNumVec_[i] = 0; continue; }

    bool secondInit = (trackNumVec_[i] == 1);
    vector<vector<double>> dcTrackPoints = trackPoints;

    measurementValidation(dcTrackPoints, targets_[i], secondInit, maxDetZ, maxDetS,
                          measVec, bboxVec, matchingVec);

    // bbox 关联/可视化
    associateBB(trackNumVec_[i], bboxVec, targets_[i]);
    updateBB(targets_[i]);

    // Second-Init：用最优单个量测初始化速度与航向
    if (secondInit) {
      if (measVec.empty()) { trackNumVec_[i] = 0; continue; }

      const Eigen::VectorXd& z = measVec.front();
      const double targetX = z(0);
      const double targetY = z(1);

      const double dx = targetX - targets_[i].x_merge_(0);
      const double dy = targetY - targets_[i].x_merge_(1);
      double targetYaw = std::atan2(dy, dx);
      NormalizeAngle(targetYaw);

      const double dist = std::hypot(dx, dy);
      double targetV = (dt > 1e-3) ? (dist / dt) : 0.0;
      const double VMAX = 30.0;
      if (targetV < 0)    targetV = 0;
      if (targetV > VMAX) targetV = VMAX;

      targets_[i].x_merge_(0)=targets_[i].x_cv_(0)=targets_[i].x_ctrv_(0)=targets_[i].x_rm_(0)=targetX;
      targets_[i].x_merge_(1)=targets_[i].x_cv_(1)=targets_[i].x_ctrv_(1)=targets_[i].x_rm_(1)=targetY;
      targets_[i].x_merge_(2)=targets_[i].x_cv_(2)=targets_[i].x_ctrv_(2)=targets_[i].x_rm_(2)=targetV;
      targets_[i].x_merge_(3)=targets_[i].x_cv_(3)=targets_[i].x_ctrv_(3)=targets_[i].x_rm_(3)=targetYaw;

      targets_[i].initMeas_ << targetX, targetY;
      trackNumVec_[i]++; // 1 -> 2
      continue;
    }

    // Track 管理
    if (!measVec.empty()) {
      if (trackNumVec_[i] < 3)        trackNumVec_[i]++;
      else if (trackNumVec_[i] == 3)  trackNumVec_[i] = 5;
      else if (trackNumVec_[i] >= 5)  trackNumVec_[i] = 5;
    } else {
      if (trackNumVec_[i] < 5)                               trackNumVec_[i] = 0;
      else if (trackNumVec_[i] >= 5 && trackNumVec_[i] < 10) trackNumVec_[i]++;
      else if (trackNumVec_[i] == 10)                        trackNumVec_[i] = 0;
    }

    if (trackNumVec_[i] == 0) continue;

    filterPDA(targets_[i], measVec, lambdaVec);
    targets_[i].PostProcessIMMUKF(lambdaVec);

    double targetVelo = targets_[i].x_merge_(2);
    targets_[i].velo_history_.push_back(targetVelo);
    if (targets_[i].velo_history_.size() == 4)
      targets_[i].velo_history_.erase(targets_[i].velo_history_.begin());


    //  * 增加调试信息
    ROS_INFO_STREAM("trk " << i
    << " tn=" << trackNumVec_[i]
    << " dt=" << dt
    << " meas_in_gate=" << measVec.size()
    << " NIS_th=" << gammaG_
    << " | v=" << targets_[i].x_merge_(2)
    << " yaw=" << targets_[i].x_merge_(3)
    << " | mu[CV,CTRV,RM]=[" << targets_[i].modeProbCV_ << ","
                            << targets_[i].modeProbCTRV_ << ","
                            << targets_[i].modeProbRM_ << "]"
    << " | Pdet=" << targets_[i].P_merge_.determinant());
  }

  // 合并过分割
  mergeOverSegmentation(targets_);

  // 为未匹配的量测创建新 track
  for (size_t i = 0; i < trackPoints.size(); ++i) {
    if (matchingVec[i] == 0) {
      double px = trackPoints[i][0], py = trackPoints[i][1];
      VectorXd initMeas(2); initMeas << px, py;
      UKF ukf; ukf.Initialize(initMeas, timestamp);
      targets_.push_back(ukf);
      trackNumVec_.push_back(1);
    }
  }

  // 输出（坐标系固定不动，直接输出即可）
  for (size_t i = 0; i < targets_.size(); ++i) {
    double tx = targets_[i].x_merge_(0);
    double ty = targets_[i].x_merge_(1);
    double mx = targets_[i].initMeas_(0);
    double my = targets_[i].initMeas_(1);
    targets_[i].distFromInit_ = std::hypot(tx - mx, ty - my);

    // 速度/朝向（无任何 ego 偏移）
    double tv   = targets_[i].x_merge_(2);
    double tyaw = targets_[i].x_merge_(3);
    if (std::isnan(tv))   tv   = 0.0;
    if (std::isnan(tyaw)) tyaw = 0.0;

    PointXYZ o; o.x = tx; o.y = ty; o.z = -1.73 / 2.0;
    targetPoints.push_back(o);

    vector<double> VandYaw{tv, tyaw};
    targetVandYaw.push_back(VandYaw);

    isStaticVec.push_back(false);
    isVisVec.push_back(targets_[i].isVisBB_);
    if (targets_[i].isVisBB_) visBBs.push_back(targets_[i].BBox_);
  }

  // 静止/动态分类（启发式）
  for (size_t i = 0; i < trackNumVec_.size(); ++i) {
    if (targets_[i].isStatic_) { isStaticVec[i] = true; continue; }
    if (trackNumVec_[i] == 5 && targets_[i].lifetime_ > 8) {
      double distThres = 3.0;
      if ((targets_[i].distFromInit_ < distThres) &&
          (targets_[i].modeProbRM_ > targets_[i].modeProbCV_ ||
           targets_[i].modeProbRM_ > targets_[i].modeProbCTRV_)) {
        isStaticVec[i] = true;
        targets_[i].isStatic_ = true;
      }
    }
  }

  trackManage = trackNumVec_;
}
