data {int N;int P;matrix[N,P] X;vector[N] time;array[N] int j;}
parameters {matrix[P,3] b;vector<lower=0>[3] sigma;}
model {
 for(k in 1:3){
   b[1,k] ~ normal(-2,1.5);b[2:P,k] ~ normal(0,.55);
 }
 sigma ~ normal(0,1.5);
 for(i in 1:N){
   real mu=X[i]*b[,j[i]];
   if(time[i]==0) target+=normal_lcdf(logit(.5/60)|mu,sigma[j[i]]);
   else target+=normal_lpdf(logit(time[i]/60)|mu,sigma[j[i]]);
 }
}
