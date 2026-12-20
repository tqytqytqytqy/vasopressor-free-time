# Read the authorised MIMIC-IV analysis matrix locally. Write aggregates only.
options(warn=2)
d=read.csv(file.path(Sys.getenv("VASO_WORK"),"vasopressor_core/main/private/model.csv"))
stopifnot(nrow(d)==2827,sum(d$death7)==295)
s=with(d,ifelse(!restart,1,ifelse(!lateoff,2,ifelse(on24,3,4))))
d$group=factor(s)
# The full-sample preprocessing constants remain fixed during all refits.
d$misslac=as.integer(is.na(d$lactate))
for (k in c('hr','map','creat','lactate','plt')) d[[k]][is.na(d[[k]])]=median(d[[k]],na.rm=TRUE)
d$max99=pmin(d$nemax,quantile(d$nemax,.99))
d$last99=pmin(d$nelast,quantile(d$nelast,.99))
f=death7~group+age+female+log2(dur)+multi+log2(max99)+log2(last99)+nelastagent+surgop+infection+imv+hr+map+log2(creat)+log2(lactate)+misslac+log2(plt)+priorK+burden+lim+prevadm
m=glm(f,data=d,family=binomial(),control=glm.control(maxit=100,epsilon=1e-12))
X=model.matrix(m)
stopifnot(nrow(X)==nrow(d),ncol(X)==24,m$converged,m$rank==24)
p=fitted(m)
A=X; A[,2:4]=0;A[,3]=1
B=X; B[,2:4]=0;B[,2]=1
pA=plogis(drop(A%*%coef(m)))
pB=plogis(drop(B%*%coef(m)))
rd=mean(pA-pB)
grad=colMeans(A*(pA*(1-pA))-B*(pB*(1-pB)))
deltab=solve(crossprod(X,X*(p*(1-p))),grad)
psi=(pA-pB-rd)/nrow(X)+drop(X%*%deltab)*(d$death7-p)
stopifnot(abs(sum(psi))<1e-6)
top=order(abs(psi),decreasing=TRUE)[1:12]
refit=function(i) {
  model=glm.fit(X[-i,],d$death7[-i],family=binomial(),control=glm.control(maxit=100,epsilon=1e-12))
  stopifnot(model$converged,model$rank==24)
  mean(plogis(A[-i,]%*%model$coefficients)-plogis(B[-i,]%*%model$coefficients))*100
}
allrd=vapply(seq_len(nrow(d)),refit,0.)
out=data.frame(fit_n=nrow(d),baseline=100*rd,selected_n=length(top),off_again_deaths_selected=sum(s[top]==2 & d$death7[top]==1),
               min_selected=min(allrd[top]),max_selected=max(allrd[top]),min_all=min(allrd),max_all=max(allrd),
               max_hat=max(hatvalues(m)),max_Cook=max(cooks.distance(m)))
write.csv(out,file.path(Sys.getenv("VASO_OUT"),"independent_check.csv"),row.names=FALSE)
print(out)
