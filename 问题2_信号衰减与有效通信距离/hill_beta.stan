// Raw Beta composite likelihood. Each template x distance x channel contributes
// one cluster-equivalent observation; means of log(y),log(1-y) are sufficient.
data {
  int<lower=1> N;
  array[N] int<lower=1,upper=9> group;
  array[N] int<lower=1,upper=3> channel;
  array[N] int<lower=1,upper=9> template_id;
  array[N] int<lower=1,upper=63> occasion;
  vector[N] log_x;
  vector<lower=0,upper=1>[N] away;
  vector[N] log_y;
  vector[N] log_one_y;
  vector<lower=0>[N] information;
}
parameters {
  vector[9] upper_logit;
  vector[9] floor_logit;
  vector[9] log_half;
  vector[9] log_shape;
  vector[3] log_phi;
  vector[9] z_template;
  vector[63] z_occasion;
  real<lower=0> sd_template;
  real<lower=0> sd_occasion;
}
transformed parameters {
  vector[9] upper_mu=inv_logit(upper_logit);
  vector[9] lower_mu=upper_mu .* inv_logit(floor_logit);
  vector[9] half_m=exp(log_half);
  vector[9] slope=exp(log_shape);
  vector[3] phi=exp(log_phi);
}
model {
  vector[N] decline=away .* inv_logit(slope[group] .* (log_x-log_half[group]));
  vector[N] hill=upper_mu[group] - (upper_mu[group]-lower_mu[group]) .* decline;
  vector[N] p=inv_logit(logit(hill)+sd_template*z_template[template_id]+sd_occasion*z_occasion[occasion]);
  vector[N] a=p .* phi[channel];
  vector[N] b=(1-p) .* phi[channel];
  upper_logit ~ normal(1.6, 1.15);
  floor_logit ~ normal(-2.2, 0.95);
  log_half ~ normal(log(105), 0.70);
  log_shape ~ normal(log(2), 0.63);
  log_phi ~ normal(log(38), 0.80);
  sd_template ~ normal(0,0.45);
  sd_occasion ~ normal(0,0.35);
  z_template ~ std_normal();
  z_occasion ~ std_normal();
  target += dot_product(information, lgamma(phi[channel])-lgamma(a)-lgamma(b)
                           +(a-1) .* log_y+(b-1) .* log_one_y);
}
