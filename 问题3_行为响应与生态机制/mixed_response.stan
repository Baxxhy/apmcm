data {
  int N; int P; int G; int K;
  matrix[N,P] X; vector[P] prior_scale;
  array[3,N] int y;
  array[N] int group; array[N] int track; vector[N] natural;
}
parameters {
  matrix[P,3] z; matrix[G,3] g; matrix[K,3] v;
  vector<lower=0>[3] group_sd; vector<lower=0>[3] track_sd;
}
transformed parameters { matrix[P,3] beta = diag_pre_multiply(prior_scale,z); }
model {
  to_vector(z) ~ std_normal(); to_vector(g) ~ std_normal(); to_vector(v) ~ std_normal();
  group_sd ~ normal(0,.6); track_sd ~ normal(0,.45);
  for (j in 1:3) {
    vector[N] re = group_sd[j]*g[group,j] + track_sd[j]*(v[track,j] .* natural);
    y[j] ~ bernoulli_logit_glm(X,re,beta[,j]);
  }
}
