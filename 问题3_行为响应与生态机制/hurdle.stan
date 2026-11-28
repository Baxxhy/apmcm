data {
  int N; int P; int G; int K;
  matrix[N,P] X; vector[P] prior_scale;
  array[3,N] int<lower=0> y; array[N] int group; array[N] int track; vector[N] natural;
  vector[N] pre_vocal; int<lower=0,upper=1> poisson_vocal;
}
parameters {
  matrix[P,3] gate_z; matrix[P,3] positive_z;
  matrix[G,2] g; matrix[K,2] v;
  vector<lower=0>[2] group_sd; vector<lower=0>[2] track_sd;
  vector[3] log_phi; vector[2] pre;
}
transformed parameters {
  matrix[P,3] gate = diag_pre_multiply(prior_scale,gate_z);
  matrix[P,3] positive = .55*diag_pre_multiply(prior_scale,positive_z);
  positive[1] += [3,1,3.4];
}
model {
  vector[N] gate_re = group_sd[1]*g[group,1] + track_sd[1]*(v[track,1] .* natural);
  vector[N] positive_re = group_sd[2]*g[group,2] + track_sd[2]*(v[track,2] .* natural);
  to_vector(gate_z) ~ std_normal(); to_vector(positive_z) ~ std_normal();
  to_vector(g) ~ std_normal(); to_vector(v) ~ std_normal();
  group_sd ~ normal(0,.55); track_sd ~ normal(0,.4);
  log_phi ~ normal(.6,.85); pre ~ normal(0,.6);
  for (j in 1:3) {
    vector[N] eta = X*gate[,j] + gate_re;
    vector[N] log_mu = X*positive[,j] + positive_re;
    real phi = exp(log_phi[j]);
    if (j==2) { eta += pre[1]*pre_vocal; log_mu += pre[2]*pre_vocal; }
    for (i in 1:N) {
      if (y[j,i]==0) target += log1m_inv_logit(eta[i]);
      else {
        target += log_inv_logit(eta[i]);
        if (j==2 && poisson_vocal==1) {
          target += poisson_log_lpmf(y[j,i] | log_mu[i]) - log1m_exp(-exp(log_mu[i]));
        } else {
          if (j!=2 && y[j,i]==60)
            target += neg_binomial_2_lccdf(59 | exp(log_mu[i]),phi);
          else
            target += neg_binomial_2_log_lpmf(y[j,i] | log_mu[i],phi);
          target += -log1m_exp(neg_binomial_2_log_lpmf(0 | log_mu[i],phi));
        }
      }
    }
  }
}
