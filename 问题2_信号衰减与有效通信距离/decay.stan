data {
 int<lower=1> N;
 array[N] int<lower=1,upper=9> g;
 vector[N] x;
 vector[N] z;
 int<lower=0,upper=1> flexible;
}
parameters {
 vector[3] baseline;
 vector[9] a_raw;
 vector[3] log_range;
 vector[9] l_raw;
 vector[3] log_shape;

 vector<lower=0.05>[3] noise;
}
transformed parameters {
 vector[9] a;
 vector[9] half;
 vector[9] shape;
 vector[N] eta;
 for (j in 1:9) {
   int m=(j-1)%3+1;
   a[j]=inv_logit(baseline[m]+0.4*a_raw[j]);
   half[j]=exp(log_range[m]+0.5*l_raw[j]);
   shape[j]=exp(flexible*(log_shape[m]));
 }
 for (i in 1:N) {
   int j=g[i];
   real log_mu=log(a[j])-(x[i]==0 ? 0 : log(2)*exp(shape[j]*(log(x[i])-log(half[j]))));
   eta[i]=log_mu-log1m_exp(log_mu);
 }
}
model {
 baseline ~ normal(1.5,1);
 a_raw ~ std_normal();
 log_range ~ normal(log(128),0.8);
 l_raw ~ std_normal();
 log_shape ~ normal(0,0.4);

 noise ~ normal(0,0.45);
 for(i in 1:N) z[i] ~ normal(eta[i],noise[(g[i]-1)%3+1]);
}
