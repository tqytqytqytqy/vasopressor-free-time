args=commandArgs(trailingOnly=TRUE)
db=args[1];out=args[2]
d=read.csv(file("stdin"))
base=c("age10","female","duration","multi")
adj=base
if(db!="SICdb"){
 d$age10=d$age/10;d$duration=log2(d$dur)
 for(k in c("hr","map","creat","lactate",if(db=="MIMIC-IV")"plt")){
    d[[paste0("miss",k)]]=as.integer(is.na(d[[k]]))
    d[[k]][is.na(d[[k]])]=median(d[[k]],na.rm=T)
 }
 d$lc=log2(d$creat);d$ll=log2(d$lactate);d$rate=d$hr/10;d$pressure=d$map/10
 if(db=="MIMIC-IV"){
   d$lp=log2(d$plt);d$peak=log2(pmin(d$nemax,quantile(d$nemax,.99)));d$last=log2(pmin(d$nelast,quantile(d$nelast,.99)))
   adj=c(base,"peak","last","nelastagent","surgop","infection","imv","rate","pressure","lc","ll","misslactate","lp","priorK","burden","lim","prevadm")
 }else{
   d$timeto=log2(1+d$day);adj=c(base,'op','vent','rate','pressure','lc','misscreat','timeto')
 }
}
model=function(z,response,grp,vars,tag,kind){
 z$y=z[[response]];z$tr=factor(z[[grp]])
 fit=glm(reformulate(c("tr",vars),"y"),data=z,family=binomial(),control=glm.control(maxit=60))
 X=model.matrix(fit);n=nrow(X);stopifnot(n==nrow(z),fit$converged,all(is.finite(coef(fit))))
 p=fitted(fit)
 L=(X*(z$y-p))%*%solve(crossprod(X,X*(p*(1-p)))/n)
 cluster=if(db=="eICU")z$site else seq_len(n)
 g=length(unique(cluster));tc=if(db=="eICU")qt(.975,g-1) else qnorm(.975)
 se=function(x) sqrt(sum(rowsum(x,cluster)^2)*g/(g-1))/n
 risk=function(k){
   A=X;A[,grep("^tr",colnames(X))]=0
   if(k!=levels(z$tr)[1]) A[,paste0("tr",k)]=1
   y=plogis(drop(A%*%coef(fit)))
   list(m=mean(y),s=y-mean(y)+drop(L%*%colMeans(A*(y*(1-y)))))
 }
 i=if(grp=="state")"3" else "1";j=if(grp=="state")"2" else "0"
 a=risk(i);b=risk(j);r=(a$m-b$m)*100;s=se(a$s-b$s)*100
 data.frame(database=db,model=kind,scenario=tag,comparison=grp,n=n,events=sum(z$y),n1=sum(z$tr==i),d1=sum(z$y[z$tr==i]),n0=sum(z$tr==j),d0=sum(z$y[z$tr==j]),r1=100*a$m,r0=100*b$m,rd=r,lo=r-tc*s,hi=r+tc*s)
}
all=list()
for(grp in c("restart","state"))for(k in if(db=="SICdb")"base" else c("base","clinical")){
 vars=if(k=="base")base else adj
 add=function(df,y,rule)all[[length(all)+1]]<<-model(df,y,grp,vars,rule,k)
 add(d,"death7","prior")
 add(subset(d,keep==1),"death7","clean")
 if(db=="MIMIC-IV")add(d,"proxy","death_at_discharge")
 if(db=="SICdb"){
   add(d,"clinical","hospital_flag_and_date");add(d,"proxy","in_case")
 }
}
tab=do.call(rbind,all)
v=subset(tab,scenario=="prior"&model==if(db=="MIMIC-IV")"clinical" else "base")
ref=switch(db,"eICU"=c(8.9151,13.3116),"MIMIC-IV"=c(5.0356,8.3559),"SICdb"=c(2.2493,5.915))
stopifnot(max(abs(v$rd-ref))<0.0002)
write.csv(tab,file.path(out,paste0(db,"_refit.csv")),row.names=FALSE)
