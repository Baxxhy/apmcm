data {
  int<lower=1> N;
  int<lower=1> P;
  int<lower=1> D;
  matrix[N, P] X;
  array[N] int<lower=0,upper=1> tv;
  int<lower=1> M;
  array[M] int<lower=1,upper=N> mono_id;
  array[M] int<lower=0,upper=1> modulated;
  array[N] int<lower=1,upper=D> day;
}
parameters {
  vector[2] intercept;
  matrix[P,2] beta;
  vector<lower=0>[2] sigma_day;
  matrix[D,2] day_z;
}
transformed parameters {
  matrix[D,2] day_effect = diag_post_multiply(day_z, sigma_day);
}
model {
  intercept ~ normal(0, 1.5);
  to_vector(beta) ~ normal(0, 0.75);
  sigma_day ~ normal(0, 0.7);
  to_vector(day_z) ~ std_normal();
  tv ~ bernoulli_logit_glm(X, intercept[1] + day_effect[day,1], beta[,1]);
  modulated ~ bernoulli_logit_glm(X[mono_id,], intercept[2] + day_effect[day[mono_id],2], beta[,2]);
}
