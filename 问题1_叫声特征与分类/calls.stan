data {
 int<lower=1> N;
 int<lower=1> P;
 matrix[N,P] X;
 array[N] int<lower=1,upper=3> y;
}
parameters {
 vector[2] a;
 matrix[P,2] b;
}
model {
 a ~ normal(0,1.5);
 to_vector(b) ~ normal(0,0.75);
 for (n in 1:N)
   y[n] ~ categorical_logit(append_row(0, a + (X[n]*b)'));
}
