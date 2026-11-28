data {
  int N; int P; matrix[N,P] X; vector[P] prior_scale;
  array[3,N] int event; matrix[3,N] t;
}
parameters { matrix[P,3] inc_z; matrix[P,3] time_z; vector[3] log_shape; }
transformed parameters {
  matrix[P,3] inc_beta = diag_pre_multiply(prior_scale,inc_z);
  matrix[P,3] time_beta = .6*diag_pre_multiply(prior_scale,time_z);
  vector<lower=0>[3] shape = exp(log_shape);
  time_beta[1] += [1, 1.7, 2.7];
}
model {
  to_vector(inc_z) ~ std_normal(); to_vector(time_z) ~ std_normal();
  log_shape ~ normal(0,.55);
  for (j in 1:3) {
    vector[N] eta = X*inc_beta[,j];
    vector[N] log_scale = X*time_beta[,j];
    for (i in 1:N) {
      if (event[j,i]==0) {
        target += log_mix(inv_logit(eta[i]),-exp(shape[j]*(log(60)-log_scale[i])),0);
      } else if (t[j,i]==0) {
        target += log_inv_logit(eta[i]) + log1m_exp(-exp(shape[j]*(log(.5)-log_scale[i])));
      } else {
        target += log_inv_logit(eta[i]) + weibull_lpdf(t[j,i] | shape[j],exp(log_scale[i]));
      }
    }
  }
}
