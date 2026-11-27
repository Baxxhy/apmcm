data {
 int N; int P; int G; int K;
 array[3] matrix[N,P] X;
 array[3,N] int y;
 array[N] int g; array[N] int tr;
 vector[P] prior_sd; vector[N] natural;
}
parameters {
 matrix[P,3] b;
 vector[G] u; vector[K] v;
 real<lower=0> sg; real<lower=0> st;
}
model {
 u ~ std_normal(); v ~ std_normal();
 sg ~ normal(0,0.7); st ~ normal(0,0.5);
 for(j in 1:3) {
   b[,j] ~ normal(rep_vector(0,P),prior_sd);
   y[j] ~ bernoulli_logit(X[j]*b[,j]+sg*u[g]+st*(v[tr] .* natural));
 }
}
