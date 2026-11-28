data { array[4,4] int<lower=0> counts; }
parameters { array[4] simplex[4] cell; }
model {
  for (i in 1:4) {
    cell[i] ~ dirichlet(rep_vector(0.5,4));
    counts[i] ~ multinomial(cell[i]);
  }
}
