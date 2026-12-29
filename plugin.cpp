#include "common.hpp"
#include "output.hpp"
#include "network.hpp"
#include "export.hpp"

static thread_local Handles<Network> models;
template<bool classifier> static Value train(int argc,Args a){
    Matrix x=readMatrix(a[0]),vx;
    Vec y=readVec(a[1],x.size()),vy;
    Options opt(a[2]);
    if(argc==5){
        vx=readMatrix(a[3],x.front().size());
        vy=readVec(a[4],vx.size());
    }
    Network model;
    model.fit(x,y,vx,vy,classifier,opt);
    return models.add(std::move(model));
}
template<bool proba> static Value infer(int,Args a){
    auto& m=models.get(a[0]);
    auto values=m.infer(readMatrix(a[1],m.width()),proba);
    if(proba) return rowsOf(values);
    Vec out;
    for(auto& row:values) out.push_back(row.front());
    return arrayOf(out);
}
static Value classes(int,Args a){return arrayOf(models.get(a[0]).labels);}
static Value history(int,Args a){return rowsOf(models.get(a[0]).history);}
static Value bestEpoch(int,Args a){return hajimu_number(models.get(a[0]).best);}
static Value closeModel(int,Args a){return models.close(a[0]);}
static Value evaluate(int,Args a){
    auto& m=models.get(a[0]);
    auto y=m.infer(readMatrix(a[1],m.width()),false);
    auto actual=readVec(a[2],y.size());
    if(m.labels.empty()){
        double absSum=0,sse=0,sst=0,mean=moments(actual).first;
        for(size_t i=0;i<actual.size();++i){
            double delta=actual[i]-y[i][0];
            absSum+=abs(delta);sse+=delta*delta;sst+=pow(actual[i]-mean,2);
        }
        finiteValue(sse);finiteValue(sst);
        return arrayOf({absSum/y.size(),sqrt(sse/y.size()),sst?finiteValue(1-sse/sst):double(!sse)});
    }
    int c=m.outputs();
    Matrix cm(c,Vec(c)),metrics;
    for(size_t i=0;i<actual.size();++i) cm[m.classId(actual[i])][m.classId(y[i][0])]++;
    double correct=0,macroF=0;
    for(int i=0;i<c;++i){
        double hits=cm[i][i],count=0,guesses=0;
        for(int j=0;j<c;++j){count+=cm[i][j];guesses+=cm[j][i];}
        double f1=(count+guesses)>0?2*hits/(count+guesses):0;
        metrics.push_back({m.labels[i],guesses?hits/guesses:0,count?hits/count:0,f1,count});
        correct+=hits;macroF+=f1/c;
    }
    auto out=hajimu_array();
    hajimu_array_push(&out,hajimu_number(correct/y.size()));
    hajimu_array_push(&out,hajimu_number(macroF));
    hajimu_array_push(&out,rowsOf(cm));hajimu_array_push(&out,rowsOf(metrics));
    return out;
}
// 同じクラスの例を各集合に最低1件ずつ割り当てる。戻り値は元データの行番号。
static Value stratified(int,Args a){
    int n=vectorLength(a[0]);
    check(n>0 && n<=200000,"行数は1〜200000です");
    auto y=readVec(a[0],n);
    double valid=num(a[1]),test=num(a[2]);
    check(valid>=0 && test>0 && valid+test<1,"検証比率とテスト比率が不正です");
    mt19937 rng(integer(a[3]));
    map<double,Vec> groups;
    for(int i=0;i<n;++i) groups[y[i]].push_back(i);
    Matrix splits(3);
    for(auto& pair:groups){
        auto& ids=pair.second;
        shuffle(ids.begin(),ids.end(),rng);
        int v=valid?max(1,int(round(ids.size()*valid))):0;
        int t=max(1,int(round(ids.size()*test)));
        check(v+t<int(ids.size()),"分割後に訓練行が残らないクラスがあります");
        for(int j=0;j<int(ids.size());++j) splits[j<t?2:j<t+v?1:0].push_back(ids[j]);
    }
    for(auto& group:splits) shuffle(group.begin(),group.end(),rng);
    return rowsOf(splits);
}
// 同一クラスを巡回配分するか、同一グループを丸ごと最小の集合に割り当てる。
template<bool grouped> static Value folds(int,Args a){
    int n=vectorLength(a[0]),k=integer(a[1],2,100);
    check(n>=k && n<=200000 && n<=1000000/k,"行数が不足、または分割結果が100万件を超えます");
    mt19937 rng(integer(a[2]));
    map<double,vector<int>> buckets;
    for(int i=0;i<n;++i) buckets[element(a[0],i)].push_back(i);
    vector<int> assignment(n);
    if constexpr(grouped){
        check(int(buckets.size())>=k,"グループ数が分割数未満です");
        vector<const vector<int>*> groups;
        for(auto& b:buckets) groups.push_back(&b.second);
        shuffle(groups.begin(),groups.end(),rng);
        stable_sort(groups.begin(),groups.end(),[](auto x,auto y){return x->size()>y->size();});
        vector<int> sizes(k);
        for(auto group:groups){
            int j=min_element(sizes.begin(),sizes.end())-sizes.begin();
            for(int i:*group) assignment[i]=j;
            sizes[j]+=int(group->size());
        }
    }else{
        int offset=0;
        for(auto& b:buckets){
            auto& ids=b.second;
            check(int(ids.size())>=k,"各クラスに分割数以上の標本が必要です");
            shuffle(ids.begin(),ids.end(),rng);
            for(int i:ids) assignment[i]=offset++%k;
        }
    }
    auto result=hajimu_array();
    for(int j=0;j<k;++j){
        Matrix split(2);
        for(int i=0;i<n;++i) split[assignment[i]==j].push_back(i);
        hajimu_array_push(&result,rowsOf(split));
    }
    return result;
}
static Value takeRows(int,Args a){
    if(a[0].type==VALUE_MATRIX || a[0].type==VALUE_NUMERIC_ARRAY){
        int n=len(a[1]);
        check(n<=200000,"抽出は20万行までです");
        if(a[0].type==VALUE_MATRIX){
            int p=a[0].matrix.cols;
            check(p>0 && p<=4096 && n<=maxCells/p,"列数またはセル数が上限を超えました");
            Matrix result(n,Vec(p));
            for(int i=0;i<n;++i){
                int row=integer(at(a[1],i));
                for(int j=0;j<p;++j) result[i][j]=matrixElement(a[0],row,j);
            }
            return rowsOf(result);
        }
        Vec values;
        for(int i=0;i<n;++i) values.push_back(element(a[0],integer(at(a[1],i))));
        return arrayOf(values);
    }
    check(len(a[0])>0 && len(a[1])<=200000,"入力行がないか抽出数が過大です");
    bool matrix=at(a[0],0).type==VALUE_ARRAY || at(a[0],0).type==VALUE_NUMERIC_ARRAY;
    int width=matrix?vectorLength(at(a[0],0)):1;
    check(width>=1 && len(a[1])<=maxCells/width,"抽出結果が大きすぎます");
    Vec v;
    Matrix m;
    for(int i=0;i<len(a[1]);++i){
        auto& row=at(a[0],integer(at(a[1],i)));
        if(matrix) m.push_back(readVec(row,width)); else v.push_back(num(row));
    }
    return matrix?rowsOf(m):arrayOf(v);
}
static Value selectColumns(int,Args a){
    auto x=readMatrix(a[0]);
    int k=len(a[1]);
    check(k>0 && k<=int(x.front().size()),"列数が不正です");
    vector<int> indices;
    set<int> seen;
    for(int j=0;j<k;++j){
        int col=integer(at(a[1],j),0,x.front().size()-1);
        check(seen.insert(col).second,"重複した列です");
        indices.push_back(col);
    }
    for(auto& row:x){
        Vec sel;
        for(int col:indices) sel.push_back(row[col]);
        row.swap(sel);
    }
    return rowsOf(x);
}
static Value exportOnnx(int,Args a){
    return writeFile(str(a[1]),model_export::encode(models.get(a[0])));
}
static Value saveModel(int,Args a){
    auto& m=models.get(a[0]);
    ostringstream out;
    out.imbue(locale::classic());
    out<<setprecision(17)<<"HNN1 "<<m.width()<<" "<<m.labels.size()<<" "<<m.relu<<" "<<m.layers.size()<<" "<<m.best<<"\n";
    for(size_t i=0;i+1<m.layers.size();++i) out<<m.layers[i].out<<" ";
    out<<m.intercept<<" "<<m.spread<<"\n";
    auto dump=[&](const Vec& v){for(double x:v) out<<x<<" ";out<<"\n";};
    dump(m.labels);dump(m.centers);dump(m.scales);
    for(auto& l:m.layers) dump(l.w);
    out<<m.history.size()<<" "<<m.history.front().size()<<"\n";
    for(auto& row:m.history) dump(row);
    check(out.good(),"保存データ生成失敗");
    return writeFile(str(a[1]),out.str());
}
static Value loadModel(int,Args a){
    auto path=fs::u8path(str(a[0]));
    check(fs::is_regular_file(path) && fs::file_size(path)<=32*1024*1024,"32MiB以下のモデルファイルが必要です");
    ifstream input(path,ios::binary);
    input.imbue(locale::classic());
    auto count=[&](int lo,int hi){
        int v;
        check(bool(input>>v) && v>=lo && v<=hi,"モデルのサイズ・形式が不正です");
        return v;
    };
    auto read=[&](){
        double x;
        check(bool(input>>x) && isfinite(x),"モデルの数値が不正です");
        return x;
    };
    auto vectorOf=[&](int n){Vec out(n);for(auto& x:out) x=read();return out;};
    string tag;
    check(bool(input>>setw(8)>>tag) && tag=="HNN1","未対応のモデルです");
    Network m;
    int width=count(1,4096),c=count(0,512);
    check(c!=1,"クラス数が不正です");
    m.relu=count(0,1);
    int depth=count(1,9);
    m.best=count(1,10000);
    vector<int> dims;
    for(int i=1;i<depth;++i) dims.push_back(count(1,2048));
    m.intercept=read();m.spread=read();
    m.labels=vectorOf(c);m.centers=vectorOf(width);m.scales=vectorOf(width);
    check(is_sorted(m.labels.begin(),m.labels.end()) &&
          adjacent_find(m.labels.begin(),m.labels.end())==m.labels.end(),"クラス順が不正です");
    check(m.spread>0 && *min_element(m.scales.begin(),m.scales.end())>0,"標準化係数が不正です");
    m.build(dims);
    for(auto& l:m.layers) for(double& w:l.w) w=read();
    int n=count(m.best,10000),fields=count(2,3);
    int best=1;
    for(int i=0;i<n;++i){
        auto row=vectorOf(fields);
        check(row[0]==i+1 && row[1]>=0 && (fields==2 || row[2]>=0),"学習履歴が不正です");
        if(fields==3 && i && row[2]<m.history[best-1][2]) best=i+1;
        m.history.push_back(std::move(row));
    }
    check(m.best==(fields==2?n:best),"最良反復と学習履歴が一致しません");
    input>>ws;
    check(input.eof() && !input.bad(),"モデル末尾に余分なデータがあります");
    return models.add(std::move(m));
}
PLUGIN("hajimu_nn",
    API("分類学習","fit_classifier",train<true>,3),
    API("回帰学習","fit_regressor",train<false>,3),
    API("検証付分類学習","fit_classifier_valid",train<true>,5),
    API("検証付回帰学習","fit_regressor_valid",train<false>,5),
    API("予測","predict",infer<false>,2),API("確率予測","predict_proba",infer<true>,2),
    API("クラス一覧","classes",classes,1),API("評価","evaluate",evaluate,3),
    API("学習履歴","history",history,1),API("最良反復","best_epoch",bestEpoch,1),
    API("層化分割","stratified_split",stratified,4),API("行抽出","take",takeRows,2),
    API("列抽出","columns",selectColumns,2),
    API("層化交差分割","stratified_kfold",folds<false>,3),
    API("群別交差分割","group_kfold",folds<true>,3),
    API("ONNX書出","export_onnx",exportOnnx,2),
    API("保存","save",saveModel,2),API("読込","load",loadModel,1),API("解放","release",closeModel,1))
