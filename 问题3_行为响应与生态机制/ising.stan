data {
  int<lower=1> N;
  int<lower=1> P;
  int<lower=1> G;
  int<lower=1> K;
  matrix[N,P] X;
  matrix[P,6] prior_scale;
  matrix[6,8] basis;
  array[N] int<lower=1,upper=8> y;
  array[N] int<lower=1,upper=G> group;
  array[N] int<lower=1,upper=K> track;
  vector[N] natural;
}
parameters {
  matrix[P,6] z;
  vector[G] group_z;
  vector[K] track_z;
  real<lower=0> group_sd;
  real<lower=0> track_sd;
}
transformed parameters {
  matrix[P,6] beta = z .* prior_scale;
}
model {
  vector[N] random_effect = group_sd * group_z[group] + track_sd * (track_z[track] .* natural);
  matrix[N,6] theta = X * beta;
  matrix[N,8] energy;
  to_vector(z) ~ std_normal();
  group_z ~ std_normal();
  track_z ~ std_normal();
  group_sd ~ normal(0,0.55);
  track_sd ~ normal(0,0.4);
  for (j in 1:3) theta[,j] += random_effect;
  energy = theta * basis;
  for (n in 1:N) y[n] ~ categorical_logit(energy[n]');
}
