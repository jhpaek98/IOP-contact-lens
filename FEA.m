
%% reproduce_SuppFig3_full360_boundarytraction.m
clear; clc; close all;

dIOP_mmHg = 1.0;

% Independent experimental inputs
GF_effective = 1.8;
dR_R_per_mmHg = 0.0006;      % 0.06%% per mmHg
strainAmplificationExp = 7.2; % from panel c, 9/1 structure

% Nominal strain inferred from electrical response
nominalStrain = (dR_R_per_mmHg/GF_effective)*dIOP_mmHg;
% Expected gap strain from independently measured strain amplification
expectedGapStrainPct = 100*nominalStrain*strainAmplificationExp;

Rout = 5.0e-3;
RringIn  = 4.35e-3;
RringOut = 4.72e-3;

% gapWidthDeg  = 12;
% gapCenterDeg = [90, 210, 330];
% Rigid island : compliant gap area ratio
% ============================================================
% RIGID ISLAND : GAP RATIO
% ============================================================
rigidGapRatio = 9;     % <-- 여기만 0, 3, 6, 9 중 하나로 변경

sectorWidthDeg = 120;

if rigidGapRatio == 0
    gapWidthDeg = 120;
else
    gapWidthDeg = sectorWidthDeg/(rigidGapRatio + 1);
end

gapCenterDeg = [90, 210, 330];
filletRadius = 0.06e-3;

fprintf('Rigid : gap ratio = %.0f:1\n', rigidGapRatio);
fprintf('Gap width = %.3f deg\n', gapWidthDeg);
fprintf('Rigid width = %.3f deg\n', sectorWidthDeg-gapWidthDeg);
filletRadius = 0.06e-3;

Esoft  = 1.54e6;
nusoft = 0.49;
%Ering  = 360e6;
%nuring = 0.20;
Ering = 2e9;
nuring = 0.35;

tFilm = 100e-6;
tRing = 50e-6;
tSoftInReinf = tFilm - tRing;

nr = 84;
nt = 540;

P = zeros(1 + nr*nt,2);
P(1,:) = [0 0];
nodeID = @(ir,j) 1 + (ir-1)*nt + mod(j-1,nt) + 1;

for ir = 1:nr
    r = Rout*ir/nr;
    for j = 1:nt
        th = 2*pi*(j-1)/nt;
        P(nodeID(ir,j),:) = [r*cos(th), r*sin(th)];
    end
end

T = zeros(nt + 2*nt*(nr-1),3);
e = 0;

for j = 1:nt
    jp = mod(j,nt)+1;
    e=e+1;
    T(e,:)=[1,nodeID(1,j),nodeID(1,jp)];
end

for ir = 1:nr-1
    for j = 1:nt
        jp = mod(j,nt)+1;

        n1=nodeID(ir,j);
        n2=nodeID(ir,jp);
        n3=nodeID(ir+1,j);
        n4=nodeID(ir+1,jp);

        e=e+1; T(e,:)=[n1,n3,n4];
        e=e+1; T(e,:)=[n1,n4,n2];
    end
end

nNode=size(P,1);
nElem=size(T,1);
nDOF=2*nNode;

centroid=(P(T(:,1),:)+P(T(:,2),:)+P(T(:,3),:))/3;
rC=hypot(centroid(:,1),centroid(:,2));
thC=mod(atan2(centroid(:,2),centroid(:,1)),2*pi);

isInRing=(rC>=RringIn)&(rC<=RringOut);

Rmid=0.5*(RringIn+RringOut);
halfGapArc=Rmid*deg2rad(gapWidthDeg/2);
halfRingWidth=0.5*(RringOut-RringIn);
rf=min([filletRadius,0.95*halfGapArc,0.95*halfRingWidth]);

isGap=false(nElem,1);

if rigidGapRatio == 0

    % 0:1 structure = no rigid island
    isGap = isInRing;

else

    for k=1:numel(gapCenterDeg)

        th0=deg2rad(gapCenterDeg(k));
        dth=atan2(sin(thC-th0),cos(thC-th0));

        s=Rmid.*dth;
        q=rC-Rmid;

        dx=abs(s)-(halfGapArc-rf);
        dy=abs(q)-(halfRingWidth-rf);

        roundedSDF = ...
            hypot(max(dx,0),max(dy,0)) + ...
            min(max(dx,dy),0) - rf;

        isGap = isGap | ...
            (isInRing & (roundedSDF<=0));

    end

end

isReinforced = isInRing & ~isGap;

elemType=ones(nElem,1);
elemType(isReinforced)=2;

Dsoft=Esoft/(1-nusoft^2)* ...
    [1 nusoft 0;
     nusoft 1 0;
     0 0 (1-nusoft)/2];

Dring=Ering/(1-nuring^2)* ...
    [1 nuring 0;
     nuring 1 0;
     0 0 (1-nuring)/2];

I=zeros(36*nElem,1);
J=zeros(36*nElem,1);
V=zeros(36*nElem,1);

Bstore=zeros(3,6,nElem);
Astore=zeros(nElem,1);

cursor=0;

for el=1:nElem
    nodes=T(el,:);
    xy=P(nodes,:);

    x1=xy(1,1); y1=xy(1,2);
    x2=xy(2,1); y2=xy(2,2);
    x3=xy(3,1); y3=xy(3,2);

    A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);

    if A<0
        T(el,[2 3])=T(el,[3 2]);
        nodes=T(el,:);
        xy=P(nodes,:);

        x1=xy(1,1); y1=xy(1,2);
        x2=xy(2,1); y2=xy(2,2);
        x3=xy(3,1); y3=xy(3,2);

        A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);
    end

    b1=y2-y3; b2=y3-y1; b3=y1-y2;
    c1=x3-x2; c2=x1-x3; c3=x2-x1;

    B=1/(2*A)* ...
        [b1 0 b2 0 b3 0;
         0 c1 0 c2 0 c3;
         c1 b1 c2 b2 c3 b3];

    if elemType(el)==1
        Ke=A*tFilm*(B'*Dsoft*B);
    else
        Ke=A*(tSoftInReinf*(B'*Dsoft*B)+tRing*(B'*Dring*B));
    end

    dof=reshape([2*nodes-1;2*nodes],1,[]);
    [ii,jj]=ndgrid(dof,dof);

    idx=cursor+(1:36);
    I(idx)=ii(:);
    J(idx)=jj(:);
    V(idx)=Ke(:);
    cursor=cursor+36;

    Bstore(:,:,el)=B;
    Astore(el)=A;
end

K=sparse(I,J,V,nDOF,nDOF);
K=(K+K')/2;

tractionTrial=1.0;
Ftrial=zeros(nDOF,1);

for j=1:nt
    jp=mod(j,nt)+1;

    n1=nodeID(nr,j);
    n2=nodeID(nr,jp);

    x1=P(n1,:);
    x2=P(n2,:);

    edgeLength=norm(x2-x1);
    mid=0.5*(x1+x2);
    normal=mid/norm(mid);

    tractionVec=tractionTrial*normal;
    fe=tractionVec(:)*(tFilm*edgeLength/2);

    Ftrial(2*n1-1:2*n1)=Ftrial(2*n1-1:2*n1)+fe;
    Ftrial(2*n2-1:2*n2)=Ftrial(2*n2-1:2*n2)+fe;
end

fixedDOF=[1;2];
anchor=nodeID(nr,1);
fixedDOF=[fixedDOF;2*anchor];

fixedDOF=unique(fixedDOF);
freeDOF=setdiff((1:nDOF)',fixedDOF);

% Utrial=zeros(nDOF,1);
% Utrial(freeDOF)=K(freeDOF,freeDOF)\Ftrial(freeDOF);
% 
% [~,~,epsMaxNodeTrial]=recoverPrincipalStrain(P,T,Utrial,Bstore,Astore);
% 
gapNodes=unique(T(isGap,:));
% trialGapMaxPct=100*max(epsMaxNodeTrial(gapNodes));
% 
% scaleFactor=expectedGapStrainPct/trialGapMaxPct;
% U=Utrial*scaleFactor;
tractionCalibrated=tractionTrial*scaleFactor;
% 
% [strainElem,epsMaxElem,epsMaxNode]= ...
%     recoverPrincipalStrain(P,T,U,Bstore,Astore);
% 
% epsMaxNodePct=100*epsMaxNode;
% epsMaxElemPct=100*epsMaxElem;
% gapMaxPct=max(epsMaxNodePct(gapNodes));

% Ftrial은 tractionTrial = 1 Pa에 해당하는 하중 벡터입니다.
% 아래 값은 기준 재료에서 한 번 보정한 뒤 모든 재료 조건에 고정해 사용합니다.
tractionAppliedPa = 123.456;  % 여기에 기준 실행에서 출력된 값(Pa)을 입력

U = zeros(nDOF,1);
U(freeDOF) = K(freeDOF,freeDOF) \ ...
             (tractionAppliedPa * Ftrial(freeDOF));

[strainElem, epsMaxElem, epsMaxNode] = ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore);

epsMaxNodePct = 100 * epsMaxNode;
epsMaxElemPct = 100 * epsMaxElem;
gapMaxPct = max(epsMaxNodePct(gapNodes));

fprintf('\n===== FIXED-LOAD FEA =====\n');
fprintf('Applied outer traction   = %.6f Pa\n', tractionAppliedPa);
fprintf('Target gap strain        = %.4f %% (reference only)\n', ...
    expectedGapStrainPct);
fprintf('Calculated gap maximum   = %.4f %%\n', gapMaxPct);
fprintf('Raw element maximum      = %.4f %%\n', max(epsMaxElemPct));

fprintf('\n===== FULL 360 BOUNDARY-TRACTION MODEL =====\n');
fprintf('Gap maximum target        = %.4f %%\n',expectedGapStrainPct);
fprintf('Calculated gap maximum    = %.4f %%\n',gapMaxPct);
fprintf('Calibrated outer traction = %.6f Pa\n',tractionCalibrated);
fprintf('Raw element maximum       = %.4f %%\n',max(epsMaxElemPct));

figure('Color','w','Position',[100 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',epsMaxNodePct, ...
    'FaceColor','interp', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
title(sprintf('Full 360^\\circ strain map at \\DeltaIOP = %.1f mmHg',dIOP_mmHg));

colormap(turbo);
caxis([0 expectedGapStrainPct]);

cb=colorbar;
ylabel(cb,'\epsilon_{max} (%)');
cb.Ticks=linspace(0,expectedGapStrainPct,5);

exportgraphics(gcf,'SuppFig3_full360_derived024_strain.png','Resolution',300);

figure('Color','w','Position',[140 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',elemType, ...
    'FaceColor','flat', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
rigidWidthDeg = sectorWidthDeg-gapWidthDeg;

title(sprintf( ...
    'Full 360^\\circ material map: %.1f^\\circ reinforced / %.1f^\\circ gap', ...
    rigidWidthDeg, gapWidthDeg));

colormap(gca,[0.78 0.92 1.00;0.10 0.10 0.45]);
cb=colorbar;
cb.Ticks=[1 2];
cb.TickLabels={'Soft','Reinforced'};

exportgraphics(gcf,'SuppFig3_full360_derived024_material.png','Resolution',300);

fprintf('\nSaved:\n');
fprintf('  SuppFig3_full360_derived024_strain.png\n');
fprintf('  SuppFig3_full360_derived024_material.png\n');

function [strainElem,epsMaxElem,epsMaxNode]= ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore)

nElem=size(T,1);
nNode=size(P,1);

strainElem=zeros(nElem,3);
epsMaxElem=zeros(nElem,1);

for el=1:nElem
    nodes=T(el,:);
    dof=reshape([2*nodes-1;2*nodes],1,[]);
    eps=Bstore(:,:,el)*U(dof);

    strainElem(el,:)=eps';

    ex=eps(1);
    ey=eps(2);
    gxy=eps(3);

    avg=0.5*(ex+ey);
    rad=sqrt((0.5*(ex-ey))^2+(0.5*gxy)^2);

    epsMaxElem(el)=avg+rad;
end

nodeArea=zeros(nNode,1);
nodeExx=zeros(nNode,1);
nodeEyy=zeros(nNode,1);
nodeGxy=zeros(nNode,1);

for el=1:nElem
    nodes=T(el,:);
    w=Astore(el);

    nodeArea(nodes)=nodeArea(nodes)+w;
    nodeExx(nodes)=nodeExx(nodes)+w*strainElem(el,1);
    nodeEyy(nodes)=nodeEyy(nodes)+w*strainElem(el,2);
    nodeGxy(nodes)=nodeGxy(nodes)+w*strainElem(el,3);
end

nodeExx=nodeExx./nodeArea;
nodeEyy=nodeEyy./nodeArea;
nodeGxy=nodeGxy./nodeArea;

avg=0.5*(nodeExx+nodeEyy);
rad=sqrt((0.5*(nodeExx-nodeEyy)).^2+(0.5*nodeGxy).^2);

epsMaxNode=avg+rad;
end




혹시 이거 변수 상관 없이 결과가 똑같이 나오게 되어있나?
…
현재 코드에서 123.456 Pa를 고정해 해석하면, 재료 물성이나 rigidGapRatio를 바꿀 때 계산된 변형률도 달라질 수 있습니다. 다만 어떤 변수를 바꾸느냐에 따라 실제 계산값과 그림에 미치는 영향이 다릅니다.

먼저, 올려주신 코드 그대로는 계산 전에 오류가 납니다. 첫 줄의 clear로 변수가 초기화되고, scaleFactor를 정의하는 줄은 주석 처리되어 있는데 아래 줄은 실행되기 때문입니다.

tractionCalibrated = tractionTrial * scaleFactor;
고정 하중 해석을 쓰시려면 이 줄과 아래쪽에서 tractionCalibrated를 출력하는 fprintf 줄을 함께 삭제하시면 됩니다. 실제 적용 하중은 이미 tractionAppliedPa로 출력됩니다.

바꾸는 변수	현재 고정 하중 코드에서의 영향
Esoft, Ering, nusoft, nuring, rigidGapRatio	재료 강성이나 보강 영역이 바뀌므로 변형률 분포와 gapMaxPct가 달라질 수 있습니다. 단, rigidGapRatio = 0이면 보강재가 없어 Ering, nuring은 결과에 영향을 주지 않습니다.
tractionAppliedPa	선형 해석이므로 다른 조건이 같으면 양의 하중을 2배로 했을 때 gapMaxPct도 2배가 됩니다. 123.456은 현재 코드에 직접 입력된 예시값입니다.
dIOP_mmHg, GF_effective, dR_R_per_mmHg, strainAmplificationExp	계산된 변형률은 그대로입니다. 이 변수들은 expectedGapStrainPct와 그림의 색상 범위에만 반영됩니다. 특히 dIOP_mmHg를 바꿔도 실제 적용 하중은 그대로입니다.
결과를 같게 만드는 부분은 주석 처리된 기존 보정 방식입니다. scaleFactor = expectedGapStrainPct / trialGapMaxPct를 조건마다 다시 계산해 U = Utrial * scaleFactor로 쓰면, 같은 목표값을 사용하는 한 각 조건의 gap 최대 변형률이 모두 0.24%에 맞춰집니다. 이때도 전체 공간 분포까지 같아지는 것은 아닙니다.

따라서 0:1, 3:1, 6:1, 9:1 구조의 변형률을 비교하려는 목적이라면, 9:1 기준 조건에서만 하중을 한 번 보정한 뒤 그 값을 123.456 자리에 넣어 모든 구조에 공통으로 적용하시면 됩니다. 비교할 때는 색상 상한이 0.24%로 고정되어 있으므로, 그림과 함께 각 실행의 Calculated gap maximum 수치를 보시는 게 정확합니다.

%% reproduce_SuppFig3_full360_boundarytraction.m
clear; clc; close all;

dIOP_mmHg = 1.0;

% Independent experimental inputs
GF_effective = 1.8;
dR_R_per_mmHg = 0.0006;      % 0.06%% per mmHg
strainAmplificationExp = 7.2; % from panel c, 9/1 structure

% Nominal strain inferred from electrical response
nominalStrain = (dR_R_per_mmHg/GF_effective)*dIOP_mmHg;
% Expected gap strain from independently measured strain amplification
expectedGapStrainPct = 100*nominalStrain*strainAmplificationExp;

Rout = 5.0e-3;
RringIn  = 4.35e-3;
RringOut = 4.72e-3;

% gapWidthDeg  = 12;
% gapCenterDeg = [90, 210, 330];
% Rigid island : compliant gap area ratio
% ============================================================
% RIGID ISLAND : GAP RATIO
% ============================================================
rigidGapRatio = 9;     % <-- 여기만 0, 3, 6, 9 중 하나로 변경

sectorWidthDeg = 120;

if rigidGapRatio == 0
    gapWidthDeg = 120;
else
    gapWidthDeg = sectorWidthDeg/(rigidGapRatio + 1);
end

gapCenterDeg = [90, 210, 330];
filletRadius = 0.06e-3;

fprintf('Rigid : gap ratio = %.0f:1\n', rigidGapRatio);
fprintf('Gap width = %.3f deg\n', gapWidthDeg);
fprintf('Rigid width = %.3f deg\n', sectorWidthDeg-gapWidthDeg);
filletRadius = 0.06e-3;

Esoft  = 1.54e6;
nusoft = 0.49;

Ering = 2e9;
nuring = 0.35;

tFilm = 100e-6;
tRing = 50e-6;
tSoftInReinf = tFilm - tRing;

nr = 84;
nt = 540;

P = zeros(1 + nr*nt,2);
P(1,:) = [0 0];
nodeID = @(ir,j) 1 + (ir-1)*nt + mod(j-1,nt) + 1;

for ir = 1:nr
    r = Rout*ir/nr;
    for j = 1:nt
        th = 2*pi*(j-1)/nt;
        P(nodeID(ir,j),:) = [r*cos(th), r*sin(th)];
    end
end

T = zeros(nt + 2*nt*(nr-1),3);
e = 0;

for j = 1:nt
    jp = mod(j,nt)+1;
    e=e+1;
    T(e,:)=[1,nodeID(1,j),nodeID(1,jp)];
end

for ir = 1:nr-1
    for j = 1:nt
        jp = mod(j,nt)+1;

        n1=nodeID(ir,j);
        n2=nodeID(ir,jp);
        n3=nodeID(ir+1,j);
        n4=nodeID(ir+1,jp);

        e=e+1; T(e,:)=[n1,n3,n4];
        e=e+1; T(e,:)=[n1,n4,n2];
    end
end

nNode=size(P,1);
nElem=size(T,1);
nDOF=2*nNode;

centroid=(P(T(:,1),:)+P(T(:,2),:)+P(T(:,3),:))/3;
rC=hypot(centroid(:,1),centroid(:,2));
thC=mod(atan2(centroid(:,2),centroid(:,1)),2*pi);

isInRing=(rC>=RringIn)&(rC<=RringOut);

Rmid=0.5*(RringIn+RringOut);
halfGapArc=Rmid*deg2rad(gapWidthDeg/2);
halfRingWidth=0.5*(RringOut-RringIn);
rf=min([filletRadius,0.95*halfGapArc,0.95*halfRingWidth]);

isGap=false(nElem,1);

if rigidGapRatio == 0

    % 0:1 structure = no rigid island
    isGap = isInRing;

else

    for k=1:numel(gapCenterDeg)

        th0=deg2rad(gapCenterDeg(k));
        dth=atan2(sin(thC-th0),cos(thC-th0));

        s=Rmid.*dth;
        q=rC-Rmid;

        dx=abs(s)-(halfGapArc-rf);
        dy=abs(q)-(halfRingWidth-rf);

        roundedSDF = ...
            hypot(max(dx,0),max(dy,0)) + ...
            min(max(dx,dy),0) - rf;

        isGap = isGap | ...
            (isInRing & (roundedSDF<=0));

    end

end

isReinforced = isInRing & ~isGap;

elemType=ones(nElem,1);
elemType(isReinforced)=2;

Dsoft=Esoft/(1-nusoft^2)* ...
    [1 nusoft 0;
     nusoft 1 0;
     0 0 (1-nusoft)/2];

Dring=Ering/(1-nuring^2)* ...
    [1 nuring 0;
     nuring 1 0;
     0 0 (1-nuring)/2];

I=zeros(36*nElem,1);
J=zeros(36*nElem,1);
V=zeros(36*nElem,1);

Bstore=zeros(3,6,nElem);
Astore=zeros(nElem,1);

cursor=0;

for el=1:nElem
    nodes=T(el,:);
    xy=P(nodes,:);

    x1=xy(1,1); y1=xy(1,2);
    x2=xy(2,1); y2=xy(2,2);
    x3=xy(3,1); y3=xy(3,2);

    A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);

    if A<0
        T(el,[2 3])=T(el,[3 2]);
        nodes=T(el,:);
        xy=P(nodes,:);

        x1=xy(1,1); y1=xy(1,2);
        x2=xy(2,1); y2=xy(2,2);
        x3=xy(3,1); y3=xy(3,2);

        A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);
    end

    b1=y2-y3; b2=y3-y1; b3=y1-y2;
    c1=x3-x2; c2=x1-x3; c3=x2-x1;

    B=1/(2*A)* ...
        [b1 0 b2 0 b3 0;
         0 c1 0 c2 0 c3;
         c1 b1 c2 b2 c3 b3];

    if elemType(el)==1
        Ke=A*tFilm*(B'*Dsoft*B);
    else
        Ke=A*(tSoftInReinf*(B'*Dsoft*B)+tRing*(B'*Dring*B));
    end

    dof=reshape([2*nodes-1;2*nodes],1,[]);
    [ii,jj]=ndgrid(dof,dof);

    idx=cursor+(1:36);
    I(idx)=ii(:);
    J(idx)=jj(:);
    V(idx)=Ke(:);
    cursor=cursor+36;

    Bstore(:,:,el)=B;
    Astore(el)=A;
end

K=sparse(I,J,V,nDOF,nDOF);
K=(K+K')/2;

tractionTrial=1.0;
Ftrial=zeros(nDOF,1);

for j=1:nt
    jp=mod(j,nt)+1;

    n1=nodeID(nr,j);
    n2=nodeID(nr,jp);

    x1=P(n1,:);
    x2=P(n2,:);

    edgeLength=norm(x2-x1);
    mid=0.5*(x1+x2);
    normal=mid/norm(mid);

    tractionVec=tractionTrial*normal;
    fe=tractionVec(:)*(tFilm*edgeLength/2);

    Ftrial(2*n1-1:2*n1)=Ftrial(2*n1-1:2*n1)+fe;
    Ftrial(2*n2-1:2*n2)=Ftrial(2*n2-1:2*n2)+fe;
end

fixedDOF=[1;2];
anchor=nodeID(nr,1);
fixedDOF=[fixedDOF;2*anchor];

fixedDOF=unique(fixedDOF);
freeDOF=setdiff((1:nDOF)',fixedDOF);

% Utrial=zeros(nDOF,1);
% Utrial(freeDOF)=K(freeDOF,freeDOF)\Ftrial(freeDOF);
% 
% [~,~,epsMaxNodeTrial]=recoverPrincipalStrain(P,T,Utrial,Bstore,Astore);
% 
gapNodes=unique(T(isGap,:));
% trialGapMaxPct=100*max(epsMaxNodeTrial(gapNodes));
% 
% scaleFactor=expectedGapStrainPct/trialGapMaxPct;
% U=Utrial*scaleFactor;
tractionCalibrated=tractionTrial*scaleFactor;
% 
% [strainElem,epsMaxElem,epsMaxNode]= ...
%     recoverPrincipalStrain(P,T,U,Bstore,Astore);
% 
% epsMaxNodePct=100*epsMaxNode;
% epsMaxElemPct=100*epsMaxElem;
% gapMaxPct=max(epsMaxNodePct(gapNodes));

% Ftrial은 tractionTrial = 1 Pa에 해당하는 하중 벡터입니다.
% 아래 값은 기준 재료에서 한 번 보정한 뒤 모든 재료 조건에 고정해 사용합니다.
tractionAppliedPa = 123.456;  % 여기에 기준 실행에서 출력된 값(Pa)을 입력

U = zeros(nDOF,1);
U(freeDOF) = K(freeDOF,freeDOF) \ ...
             (tractionAppliedPa * Ftrial(freeDOF));

[strainElem, epsMaxElem, epsMaxNode] = ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore);

epsMaxNodePct = 100 * epsMaxNode;
epsMaxElemPct = 100 * epsMaxElem;
gapMaxPct = max(epsMaxNodePct(gapNodes));

fprintf('\n===== FIXED-LOAD FEA =====\n');
fprintf('Applied outer traction   = %.6f Pa\n', tractionAppliedPa);
fprintf('Target gap strain        = %.4f %% (reference only)\n', ...
    expectedGapStrainPct);
fprintf('Calculated gap maximum   = %.4f %%\n', gapMaxPct);
fprintf('Raw element maximum      = %.4f %%\n', max(epsMaxElemPct));

fprintf('\n===== FULL 360 BOUNDARY-TRACTION MODEL =====\n');
fprintf('Gap maximum target        = %.4f %%\n',expectedGapStrainPct);
fprintf('Calculated gap maximum    = %.4f %%\n',gapMaxPct);
fprintf('Calibrated outer traction = %.6f Pa\n',tractionCalibrated);
fprintf('Raw element maximum       = %.4f %%\n',max(epsMaxElemPct));

figure('Color','w','Position',[100 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',epsMaxNodePct, ...
    'FaceColor','interp', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
title(sprintf('Full 360^\\circ strain map at \\DeltaIOP = %.1f mmHg',dIOP_mmHg));

colormap(turbo);
caxis([0 expectedGapStrainPct]);

cb=colorbar;
ylabel(cb,'\epsilon_{max} (%)');
cb.Ticks=linspace(0,expectedGapStrainPct,5);

exportgraphics(gcf,'SuppFig3_full360_derived024_strain.png','Resolution',300);

figure('Color','w','Position',[140 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',elemType, ...
    'FaceColor','flat', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
rigidWidthDeg = sectorWidthDeg-gapWidthDeg;

title(sprintf( ...
    'Full 360^\\circ material map: %.1f^\\circ reinforced / %.1f^\\circ gap', ...
    rigidWidthDeg, gapWidthDeg));

colormap(gca,[0.78 0.92 1.00;0.10 0.10 0.45]);
cb=colorbar;
cb.Ticks=[1 2];
cb.TickLabels={'Soft','Reinforced'};

exportgraphics(gcf,'SuppFig3_full360_derived024_material.png','Resolution',300);

fprintf('\nSaved:\n');
fprintf('  SuppFig3_full360_derived024_strain.png\n');
fprintf('  SuppFig3_full360_derived024_material.png\n');

function [strainElem,epsMaxElem,epsMaxNode]= ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore)

nElem=size(T,1);
nNode=size(P,1);

strainElem=zeros(nElem,3);
epsMaxElem=zeros(nElem,1);

for el=1:nElem
    nodes=T(el,:);
    dof=reshape([2*nodes-1;2*nodes],1,[]);
    eps=Bstore(:,:,el)*U(dof);

    strainElem(el,:)=eps';

    ex=eps(1);
    ey=eps(2);
    gxy=eps(3);

    avg=0.5*(ex+ey);
    rad=sqrt((0.5*(ex-ey))^2+(0.5*gxy)^2);

    epsMaxElem(el)=avg+rad;
end

nodeArea=zeros(nNode,1);
nodeExx=zeros(nNode,1);
nodeEyy=zeros(nNode,1);
nodeGxy=zeros(nNode,1);

for el=1:nElem
    nodes=T(el,:);
    w=Astore(el);

    nodeArea(nodes)=nodeArea(nodes)+w;
    nodeExx(nodes)=nodeExx(nodes)+w*strainElem(el,1);
    nodeEyy(nodes)=nodeEyy(nodes)+w*strainElem(el,2);
    nodeGxy(nodes)=nodeGxy(nodes)+w*strainElem(el,3);
end

nodeExx=nodeExx./nodeArea;
nodeEyy=nodeEyy./nodeArea;
nodeGxy=nodeGxy./nodeArea;

avg=0.5*(nodeExx+nodeEyy);
rad=sqrt((0.5*(nodeExx-nodeEyy)).^2+(0.5*nodeGxy).^2);

epsMaxNode=avg+rad;
end




이거 주석이랑 한글 다 지워줘
…
clear; clc; close all;

dIOP_mmHg = 1.0;

GF_effective = 1.8;
dR_R_per_mmHg = 0.0006;
strainAmplificationExp = 7.2;

nominalStrain = (dR_R_per_mmHg/GF_effective)*dIOP_mmHg;
expectedGapStrainPct = 100*nominalStrain*strainAmplificationExp;

Rout = 5.0e-3;
RringIn  = 4.35e-3;
RringOut = 4.72e-3;

rigidGapRatio = 9;
sectorWidthDeg = 120;

if rigidGapRatio == 0
    gapWidthDeg = 120;
else
    gapWidthDeg = sectorWidthDeg/(rigidGapRatio + 1);
end

gapCenterDeg = [90, 210, 330];
filletRadius = 0.06e-3;

fprintf('Rigid : gap ratio = %.0f:1\n', rigidGapRatio);
fprintf('Gap width = %.3f deg\n', gapWidthDeg);
fprintf('Rigid width = %.3f deg\n', sectorWidthDeg-gapWidthDeg);
filletRadius = 0.06e-3;

Esoft  = 1.54e6;
nusoft = 0.49;

Ering = 2e9;
nuring = 0.35;

tFilm = 100e-6;
tRing = 50e-6;
tSoftInReinf = tFilm - tRing;

nr = 84;
nt = 540;

P = zeros(1 + nr*nt,2);
P(1,:) = [0 0];
nodeID = @(ir,j) 1 + (ir-1)*nt + mod(j-1,nt) + 1;

for ir = 1:nr
    r = Rout*ir/nr;
    for j = 1:nt
        th = 2*pi*(j-1)/nt;
        P(nodeID(ir,j),:) = [r*cos(th), r*sin(th)];
    end
end

T = zeros(nt + 2*nt*(nr-1),3);
e = 0;

for j = 1:nt
    jp = mod(j,nt)+1;
    e=e+1;
    T(e,:)=[1,nodeID(1,j),nodeID(1,jp)];
end

for ir = 1:nr-1
    for j = 1:nt
        jp = mod(j,nt)+1;

        n1=nodeID(ir,j);
        n2=nodeID(ir,jp);
        n3=nodeID(ir+1,j);
        n4=nodeID(ir+1,jp);

        e=e+1; T(e,:)=[n1,n3,n4];
        e=e+1; T(e,:)=[n1,n4,n2];
    end
end

nNode=size(P,1);
nElem=size(T,1);
nDOF=2*nNode;

centroid=(P(T(:,1),:)+P(T(:,2),:)+P(T(:,3),:))/3;
rC=hypot(centroid(:,1),centroid(:,2));
thC=mod(atan2(centroid(:,2),centroid(:,1)),2*pi);

isInRing=(rC>=RringIn)&(rC<=RringOut);

Rmid=0.5*(RringIn+RringOut);
halfGapArc=Rmid*deg2rad(gapWidthDeg/2);
halfRingWidth=0.5*(RringOut-RringIn);
rf=min([filletRadius,0.95*halfGapArc,0.95*halfRingWidth]);

isGap=false(nElem,1);

if rigidGapRatio == 0
    isGap = isInRing;
else
    for k=1:numel(gapCenterDeg)
        th0=deg2rad(gapCenterDeg(k));
        dth=atan2(sin(thC-th0),cos(thC-th0));

        s=Rmid.*dth;
        q=rC-Rmid;

        dx=abs(s)-(halfGapArc-rf);
        dy=abs(q)-(halfRingWidth-rf);

        roundedSDF = ...
            hypot(max(dx,0),max(dy,0)) + ...
            min(max(dx,dy),0) - rf;

        isGap = isGap | ...
            (isInRing & (roundedSDF<=0));
    end
end

isReinforced = isInRing & ~isGap;

elemType=ones(nElem,1);
elemType(isReinforced)=2;

Dsoft=Esoft/(1-nusoft^2)* ...
    [1 nusoft 0;
     nusoft 1 0;
     0 0 (1-nusoft)/2];

Dring=Ering/(1-nuring^2)* ...
    [1 nuring 0;
     nuring 1 0;
     0 0 (1-nuring)/2];

I=zeros(36*nElem,1);
J=zeros(36*nElem,1);
V=zeros(36*nElem,1);

Bstore=zeros(3,6,nElem);
Astore=zeros(nElem,1);

cursor=0;

for el=1:nElem
    nodes=T(el,:);
    xy=P(nodes,:);

    x1=xy(1,1); y1=xy(1,2);
    x2=xy(2,1); y2=xy(2,2);
    x3=xy(3,1); y3=xy(3,2);

    A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);

    if A<0
        T(el,[2 3])=T(el,[3 2]);
        nodes=T(el,:);
        xy=P(nodes,:);

        x1=xy(1,1); y1=xy(1,2);
        x2=xy(2,1); y2=xy(2,2);
        x3=xy(3,1); y3=xy(3,2);

        A=0.5*det([1 x1 y1;1 x2 y2;1 x3 y3]);
    end

    b1=y2-y3; b2=y3-y1; b3=y1-y2;
    c1=x3-x2; c2=x1-x3; c3=x2-x1;

    B=1/(2*A)* ...
        [b1 0 b2 0 b3 0;
         0 c1 0 c2 0 c3;
         c1 b1 c2 b2 c3 b3];

    if elemType(el)==1
        Ke=A*tFilm*(B'*Dsoft*B);
    else
        Ke=A*(tSoftInReinf*(B'*Dsoft*B)+tRing*(B'*Dring*B));
    end

    dof=reshape([2*nodes-1;2*nodes],1,[]);
    [ii,jj]=ndgrid(dof,dof);

    idx=cursor+(1:36);
    I(idx)=ii(:);
    J(idx)=jj(:);
    V(idx)=Ke(:);
    cursor=cursor+36;

    Bstore(:,:,el)=B;
    Astore(el)=A;
end

K=sparse(I,J,V,nDOF,nDOF);
K=(K+K')/2;

tractionTrial=1.0;
Ftrial=zeros(nDOF,1);

for j=1:nt
    jp=mod(j,nt)+1;

    n1=nodeID(nr,j);
    n2=nodeID(nr,jp);

    x1=P(n1,:);
    x2=P(n2,:);

    edgeLength=norm(x2-x1);
    mid=0.5*(x1+x2);
    normal=mid/norm(mid);

    tractionVec=tractionTrial*normal;
    fe=tractionVec(:)*(tFilm*edgeLength/2);

    Ftrial(2*n1-1:2*n1)=Ftrial(2*n1-1:2*n1)+fe;
    Ftrial(2*n2-1:2*n2)=Ftrial(2*n2-1:2*n2)+fe;
end

fixedDOF=[1;2];
anchor=nodeID(nr,1);
fixedDOF=[fixedDOF;2*anchor];

fixedDOF=unique(fixedDOF);
freeDOF=setdiff((1:nDOF)',fixedDOF);

gapNodes=unique(T(isGap,:));
tractionCalibrated=tractionTrial*scaleFactor;

tractionAppliedPa = 123.456;

U = zeros(nDOF,1);
U(freeDOF) = K(freeDOF,freeDOF) \ ...
             (tractionAppliedPa * Ftrial(freeDOF));

[strainElem, epsMaxElem, epsMaxNode] = ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore);

epsMaxNodePct = 100 * epsMaxNode;
epsMaxElemPct = 100 * epsMaxElem;
gapMaxPct = max(epsMaxNodePct(gapNodes));

fprintf('\n===== FIXED-LOAD FEA =====\n');
fprintf('Applied outer traction   = %.6f Pa\n', tractionAppliedPa);
fprintf('Target gap strain        = %.4f %% (reference only)\n', ...
    expectedGapStrainPct);
fprintf('Calculated gap maximum   = %.4f %%\n', gapMaxPct);
fprintf('Raw element maximum      = %.4f %%\n', max(epsMaxElemPct));

fprintf('\n===== FULL 360 BOUNDARY-TRACTION MODEL =====\n');
fprintf('Gap maximum target        = %.4f %%\n',expectedGapStrainPct);
fprintf('Calculated gap maximum    = %.4f %%\n',gapMaxPct);
fprintf('Calibrated outer traction = %.6f Pa\n',tractionCalibrated);
fprintf('Raw element maximum       = %.4f %%\n',max(epsMaxElemPct));

figure('Color','w','Position',[100 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',epsMaxNodePct, ...
    'FaceColor','interp', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
title(sprintf('Full 360^\\circ strain map at \\DeltaIOP = %.1f mmHg',dIOP_mmHg));

colormap(turbo);
caxis([0 expectedGapStrainPct]);

cb=colorbar;
ylabel(cb,'\epsilon_{max} (%)');
cb.Ticks=linspace(0,expectedGapStrainPct,5);

exportgraphics(gcf,'SuppFig3_full360_derived024_strain.png','Resolution',300);

figure('Color','w','Position',[140 60 900 820]);
patch('Faces',T,'Vertices',P*1e3, ...
    'FaceVertexCData',elemType, ...
    'FaceColor','flat', ...
    'EdgeColor','none');

axis equal;
xlim([-5.15 5.15]);
ylim([-5.15 5.15]);
xlabel('x (mm)');
ylabel('y (mm)');
rigidWidthDeg = sectorWidthDeg-gapWidthDeg;

title(sprintf( ...
    'Full 360^\\circ material map: %.1f^\\circ reinforced / %.1f^\\circ gap', ...
    rigidWidthDeg, gapWidthDeg));

colormap(gca,[0.78 0.92 1.00;0.10 0.10 0.45]);
cb=colorbar;
cb.Ticks=[1 2];
cb.TickLabels={'Soft','Reinforced'};

exportgraphics(gcf,'SuppFig3_full360_derived024_material.png','Resolution',300);

fprintf('\nSaved:\n');
fprintf('  SuppFig3_full360_derived024_strain.png\n');
fprintf('  SuppFig3_full360_derived024_material.png\n');

function [strainElem,epsMaxElem,epsMaxNode]= ...
    recoverPrincipalStrain(P,T,U,Bstore,Astore)

nElem=size(T,1);
nNode=size(P,1);

strainElem=zeros(nElem,3);
epsMaxElem=zeros(nElem,1);

for el=1:nElem
    nodes=T(el,:);
    dof=reshape([2*nodes-1;2*nodes],1,[]);
    eps=Bstore(:,:,el)*U(dof);

    strainElem(el,:)=eps';

    ex=eps(1);
    ey=eps(2);
    gxy=eps(3);

    avg=0.5*(ex+ey);
    rad=sqrt((0.5*(ex-ey))^2+(0.5*gxy)^2);

    epsMaxElem(el)=avg+rad;
end

nodeArea=zeros(nNode,1);
nodeExx=zeros(n




