#pragma once

#include <vector>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

class UKF {
public:
  using MatrixXd = Eigen::MatrixXd;
  using VectorXd = Eigen::VectorXd;

  UKF();
  ~UKF();

  // 外部调用
  void Initialize(VectorXd z, double timestamp_sec);
  void ProcessIMMUKF(double dt);                    // IMM Step-1/2 + 3个模型预测 + 3个模型的 LiDAR更新(产生z_pred/S/K)
  void PostProcessIMMUKF(std::vector<double> lambdaVec); // IMM Step-3/4：更新模型概率 + 融合

  // IMM 细分步骤（外部一般不单独调）
  void MixingProbability();                         // Step-1
  void Interaction();                               // Step-2
  void UpdateModeProb(const std::vector<double>& lambdaVec); // Step-3
  void MergeEstimationAndCovariance();              // Step-4

  // 内部模型
  void Prediction(double delta_t, int modelInd);    // 0:CV, 1:CTRV, 2:RM (随机游走)
  void UpdateLidar(int modelInd);

  // ====== 公共成员（与 imm_ukf_jpda 交互所需） ======
  // 多模型的状态/协方差
  MatrixXd x_merge_, P_merge_;
  MatrixXd x_cv_,    P_cv_;
  MatrixXd x_ctrv_,  P_ctrv_;
  MatrixXd x_rm_,    P_rm_;

  // IMM 模式概率
  double modeProbCV_, modeProbCTRV_, modeProbRM_;

  // 量测预测/增益/协方差（LiDAR）
  VectorXd zPredCVl_, zPredCTRVl_, zPredRMl_;
  MatrixXd lS_cv_, lS_ctrv_, lS_rm_;
  MatrixXd K_cv_,  K_ctrv_,  K_rm_;

  // 过程/量测噪声
  double std_a_cv_, std_a_ctrv_, std_a_rm_;
  double std_cv_yawdd_, std_ctrv_yawdd_, std_rm_yawdd_;
  double std_laspx_, std_laspy_;

  // sigma 点、维度
  int n_x_, n_aug_;
  double lambda_, lambda_aug_;
  VectorXd weights_;
  MatrixXd Xsig_pred_cv_, Xsig_pred_ctrv_, Xsig_pred_rm_;

  // 时间戳
  double time_us_;
  bool   is_initialized_;

  // IMM 模式转移矩阵（按行：上一模式 -> 当前模式）
  // p1_: CV->[CV,CTRV,RM], p2_: CTRV->[...], p3_: RM->[...]
  std::vector<double> p1_, p2_, p3_;

  // 模式混合概率（Step-1结果，用于Step-2交互）
  double modeMatchProbCV2CV_,   modeMatchProbCTRV2CV_,   modeMatchProbRM2CV_;
  double modeMatchProbCV2CTRV_, modeMatchProbCTRV2CTRV_, modeMatchProbRM2CTRV_;
  double modeMatchProbCV2RM_,   modeMatchProbCTRV2RM_,   modeMatchProbRM2RM_;

  // 目标“生命周期”等辅助字段（对外流程已在用）
  int    lifetime_;
  bool   isStatic_;
  std::vector<double> velo_history_;

  // BBox 可视化相关（对外在用）
  bool isVisBB_;
  pcl::PointCloud<pcl::PointXYZ> BBox_;
  pcl::PointCloud<pcl::PointXYZ> bestBBox_;
  double bestYaw_;
  double bb_yaw_, bb_area_;

  // 记录初始量测、里程（外部使用）
  VectorXd initMeas_;
  double   distFromInit_;

  // （若外部仍会填写）本地系增量缓存 —— 不参与滤波，仅保持接口一致
  std::vector<VectorXd> local2local_;
  std::vector<double>   local2localYawVec_;

private:
  // 运动模型（内部使用）
  void Cv(double p_x, double p_y, double v, double yaw, double yawd,
          double nu_a, double nu_yawdd, double delta_t, std::vector<double>& state);
  void Ctrv(double p_x, double p_y, double v, double yaw, double yawd,
            double nu_a, double nu_yawdd, double delta_t, std::vector<double>& state);
  void randomMotion(double p_x, double p_y, double v, double yaw, double yawd,
                    double nu_a, double nu_yawdd, double delta_t, std::vector<double>& state);
};
