# Data arrive in memory through stdin. No row-level files.
args=commandArgs(trailingOnly=TRUE)
d=read.csv(file("stdin"))
d$state=factor(d$state)
f=glm(y~.,data=d[,setdiff(names(d),"site")], family=binomial(),control=glm.control(maxit=70,epsilon=1e-11))
X=model.matrix(f);n=nrow(X);p=fitted(f)
stopifnot(n==nrow(d), f$converged, all(is.finite(coef(f))), f$rank==ncol(X))
bread=solve(crossprod(X,X*(p*(1-p))))
B=(X*(d$y-p))%*%bread
risk=function(k){
 A=X;A[,grep("^state",colnames(A))]=0
 if(k!=levels(d$state)[1])A[,paste0("state",k)]=1
 pp=plogis(drop(A%*%coef(f)))
 list(m=mean(pp),i=(pp-mean(pp))/n+drop(B%*%colMeans(A*(pp*(1-pp)))))
}
a=risk("3");b=risk("2")
g=length(unique(d$site))
se=sqrt(sum(rowsum(a$i-b$i,d$site)^2)*g/(g-1))
cr=if(args[1]=="eICU")qt(.975,g-1) else qnorm(.975)
diff=a$m-b$m
cat(sprintf("%.10f",100*c(a$m,b$m,diff,diff-cr*se,diff+cr*se)))
