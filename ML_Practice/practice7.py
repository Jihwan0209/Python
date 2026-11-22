# PythonML Practice7: 비지도학습 기반 통신사 고객 등급화
# 데이터셋: 통신사 고객의 가입 기간 및 요금 청구 데이터
# URL: 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'

import pandas as pd
url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
df = pd.read_csv(url)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])
X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]

# [단계 1] 수치형 정제 및 데이터 표준화
# 1. 가입 기간(개월)과 요금(달러) 간의 단위 차이를 보정하기 위해 StandardScaler().fit_transform(X)를 적용하여 X_scaled를 생성하세요.
from sklearn.preprocessing import StandardScaler
ss = StandardScaler()
X_scaled = ss.fit_transform( X )
# [단계 2] 엘보우 기법(SSE) 및 실루엣 계수를 활용한 최적의 K 탐색
# 1. k를 2부터 10까지(range(2, 11)) 반복하면서 KMeans(n_clusters=k)의 fit_predict(X_scaled)를 수행하세요.
# 2. 각 k별 오차제곱합(model.inertia_)과 실루엣 점수(silhouette_score(X_scaled, preds))를 각각의 리스트에 저장하세요.
# 3. k에 따른 SSE 변화 차트와 실루엣 점수 변화 차트를 각각 선 그래프(marker='o')로 시각화하여 최적의 K 지점을 확인하세요.
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
sse_list = [ ]
sil_list = [ ]
for k in range( 2, 11 ) :
    model = KMeans( n_clusters=k , random_state=42 )
    preds = model.fit_predict( X_scaled )
    sse_list.append( model.inertia_ )
    sil_list.append( silhouette_score( X_scaled , preds ) )
plt.plot( range( 2, 11 ) , sse_list , marker='o' )
plt.show()
plt.plot( range( 2, 11 ) , sil_list , marker='o' )
plt.show()
# [단계 3] 최적의 K 기반 K-Means 모델 생성 및 군집 예측
# 1. 이전 단계에서 도출된 최적의 군집 수(n_clusters=k)로 최종 KMeans 모델을 생성하세요.
# 2. fit_predict(X_scaled)를 실행하여 고객별 군집 번호를 예측하고, 원본 데이터프레임 X에 'cluster' 컬럼으로 추가하세요.
# 3. X['cluster'].value_counts()를 출력하여 각 군집별 고객 분포를 확인하세요.
best_model = KMeans( n_clusters=3 , random_state=42 )
X['cluster'] = best_model.fit_predict( X_scaled )
print( X['cluster'].value_counts() )
# [단계 4] 주성분 분석(PCA)을 통한 2차원 차원 축소
# 1. 3차원 고객 요금/기간 데이터를 2D 평면에 시각화하기 위해 PCA(n_components=2) 객체를 생성하고 X_scaled에 fit_transform()을 적용하여 X_pca를 생성하세요.
# 2. pca.components_.T를 출력하여 주성분 1(PC1)과 주성분 2(PC2)에 영향을 주는 원본 피처('tenure', 'MonthlyCharges', 'TotalCharges')의 가중치를 확인하세요.
# 3. 축소된 좌표 값을 원본 데이터프레임 X의 'PC1', 'PC2' 컬럼으로 각각 추가하세요.
from sklearn.decomposition import PCA
pca = PCA( n_components=2 )
X_pca = pca.fit_transform( X_scaled )
print( pca.components_.T )
X['PC1'] = X_pca[ : , 0 ]
X['PC2'] = X_pca[ : , 1 ]
# [단계 5] 총 청구액 평균 기준 군집 정렬 및 고객 등급 자동 라벨링
# 1. 군집별 'TotalCharges' 평균을 X.groupby('cluster')['TotalCharges'].mean()으로 계산하고 오름차순(ascending=True)으로 정렬하세요.
# 2. 누적 매출 기여도가 낮은 군집부터 순서대로 'Grade1', 'Grade2', ... 등급을 부여하는 딕셔너리(label_map)를 자동 생성하세요.
# 3. replace(label_map)를 이용해 X['cluster_label'] 컬럼을 생성한다.
cluster_means = X.groupby('cluster')['TotalCharges'].mean()
sorted_cluster = cluster_means.sort_values( ascending=True )
print( sorted_cluster )
label_map = { }
for idx, cluster_id in enumerate( sorted_cluster.index , start=1 ) :
    label_map[ cluster_id ] = f'Grade{idx}'
print( label_map )
X['cluster_label'] = X['cluster'].replace( label_map )
print( X.head() )
# [단계 6] PCA 산점도 최종 시각화
# 1. label_map.values() 순서대로 반복문을 실행하여 각 등급('Grade1', 'Grade2', ...)별 데이터를 추출하세요.
# 2. matplotlib.pyplot의 plt.scatter()를 이용해 x축은 'PC1', y축은 'PC2'로 각 등급별 산점도를 원형 마커('o')로 겹쳐 그리세요.
for lbl in label_map.values() :
    sub = X[ X['cluster_label'] == lbl ]
    plt.scatter( sub['PC1'] , sub['PC2'] , marker='o' , label=lbl )
plt.legend()
plt.show()