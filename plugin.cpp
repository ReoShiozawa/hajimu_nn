#include "common.hpp"
#include "output.hpp"
#include "network.hpp"
#include "export.hpp"

static thread_local Handles<Network> models;
#include "ensemble.hpp"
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
enum class Split { Random, Stratified, Group };
template<Split mode> static Value holdout(int,Args a){
    int n=mode==Split::Random?integer(a[0],2,200000):vectorLength(a[0]);
    check(n>0 && n<=200000,"行数は1〜200000です");
    double valid=num(a[1]),test=num(a[2]);
    check(valid>=0 && test>0 && valid+test<1,"検証比率とテスト比率が不正です");
    mt19937 rng(integer(a[3]));
    Matrix splits(3);
    auto distribute=[&](auto& ids,auto append){
        shuffle(ids.begin(),ids.end(),rng);
        int v=valid?max(1,int(round(ids.size()*valid))):0;
        int t=max(1,int(round(ids.size()*test)));
        check(v+t<int(ids.size()),"訓練用の行またはグループが残りません。比率を下げてください");
        for(int j=0;j<int(ids.size());++j) append(splits[j<t?2:j<t+v?1:0],ids[j]);
    };
    map<double,Vec> groups;
    for(int i=0;i<n;++i) groups[mode==Split::Random?0.:element(a[0],i)].push_back(i);
    if constexpr(mode==Split::Group){
        // 同じ由来の行は分離しない。比率は行数ではなく異なるグループの数に対するもの。
        vector<const Vec*> units;
        for(auto& entry:groups) units.push_back(&entry.second);
        distribute(units,[](Vec& dest,const Vec* ids){dest.insert(dest.end(),ids->begin(),ids->end());});
    }else{
        for(auto& entry:groups)
            distribute(entry.second,[](Vec& dest,double id){dest.push_back(id);});
    }
    for(auto& group:splits) shuffle(group.begin(),group.end(),rng);
    return rowsOf(splits,true);
}
// 同一クラスを巡回配分するか、同一グループを丸ごと最小の集合に割り当てる。
template<Split mode> static Value folds(int,Args a){
    int n=mode==Split::Random?integer(a[0],2,200000):vectorLength(a[0]),k=integer(a[1],2,100);
    check(n>=k && n<=200000 && n<=1000000/k,"行数が不足、または分割結果が100万件を超えます");
    mt19937 rng(integer(a[2]));
    map<double,vector<int>> buckets;
    for(int i=0;i<n;++i) buckets[mode==Split::Random?0.:element(a[0],i)].push_back(i);
    vector<int> assignment(n);
    if constexpr(mode==Split::Group){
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
        hajimu_array_push(&result,rowsOf(split,true));
    }
    return result;
}
// 時系列では直前の gap 行を訓練から除外し、評価期間を順に前進させる。
static Value timeSeriesSplit(int,Args a){
    int n=integer(a[0],3,200000),k=integer(a[1],2,100);
    int test=integer(a[2],1,n),gap=integer(a[3],0,n);
    check(k*test+gap<n,"最初の訓練区間が空です");
    check(n<=1000000/k,"分割結果が大きすぎます");
    auto result=hajimu_array();
    for(int i=0;i<k;++i){
        int start=n-(k-i)*test;
        Matrix split{Vec(start-gap),Vec(test)};
        iota(split[0].begin(),split[0].end(),0);
        iota(split[1].begin(),split[1].end(),start);
        hajimu_array_push(&result,rowsOf(split,true));
    }
    return result;
}

static Value permutationImportance(int,Args a){
    const auto& m=models.get(a[0]);
    Matrix x=readMatrix(a[1],m.width());
    Vec y=readVec(a[2],x.size());
    int repeats=integer(a[3],1,100);
    mt19937 rng(integer(a[4]));
    int64_t params=0;
    for(const auto& layer:m.layers) params+=layer.w.size();
    check(x.size()>=2 && params*int64_t(x.size())<=5000000000LL/(1+m.width()*repeats),
          "評価行を2行以上にし、行数・反復数・モデル規模を確認してください");
    m.normalize(x);
    if(!m.labels.empty()) m.encode(y);
    vector<int> order(x.size());
    iota(order.begin(),order.end(),0);
    // 一度に全行の確率表を作らず、分類は対数損失、回帰は元単位のRMSEで比較する。
    auto score=[&](){
        double loss=0;
        for(int i=0;i<int(y.size());i+=256){
            int n=min(256,int(y.size())-i);
            auto state=m.forward(x,order,i,n,&y,&loss);
            if(m.labels.empty()) for(int j=0;j<n;++j){
                double error=state.back()[j]*m.spread+m.intercept-y[i+j];
                loss+=error*error;
            }
        }
        double mean=finiteValue(loss/y.size());
        return m.labels.empty()?sqrt(mean):mean;
    };
    double baseline=score();
    Matrix report;
    Vec original(x.size()),shuffled;
    for(int col=0;col<m.width();++col){
        for(size_t i=0;i<x.size();++i) original[i]=x[i][col];
        double mean=0,ss=0;
        for(int r=1;r<=repeats;++r){
            shuffled=original;
            shuffle(shuffled.begin(),shuffled.end(),rng);
            for(size_t i=0;i<x.size();++i) x[i][col]=shuffled[i];
            double delta=score()-baseline,change=delta-mean;
            mean+=change/r;
            ss+=change*(delta-mean);
        }
        for(size_t i=0;i<x.size();++i) x[i][col]=original[i];
        report.push_back({finiteValue(mean),finiteValue(sqrt(ss/repeats))});
    }
    auto result=hajimu_array();
    hajimu_array_push(&result,hajimu_number(baseline));
    hajimu_array_push(&result,rowsOf(report));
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
static Value resumeModel(int,Args a){
    // 追加学習中の例外で、呼び出し元の採用済みモデルを壊さない。
    Network next=models.get(a[0]);
    Matrix x=readMatrix(a[1],next.width());
    Vec y=readVec(a[2],x.size());
    next.continueFit(x,y,integer(a[3],1,10000));
    return models.add(std::move(next));
}
static Value canResume(int,Args a){return hajimu_bool(models.get(a[0]).training.has_value());}
template<bool checkpoint> static Value saveModel(int,Args a){
    auto& m=models.get(a[0]);
    check(!checkpoint || m.training.has_value(),"学習状態がありません。再開可能を指定して学習してください");
    ostringstream out;
    out.imbue(locale::classic());
    out<<setprecision(17)<<(checkpoint?"HNC1 ":"HNN1 ")<<m.width()<<" "<<m.labels.size()<<" "<<m.relu<<" "<<m.layers.size()<<" "<<m.best<<"\n";
    for(size_t i=0;i+1<m.layers.size();++i) out<<m.layers[i].out<<" ";
    out<<m.intercept<<" "<<m.spread<<"\n";
    auto dump=[&](const Vec& v){for(double x:v) out<<x<<" ";out<<"\n";};
    dump(m.labels);dump(m.centers);dump(m.scales);
    for(auto& l:m.layers) dump(l.w);
    out<<m.history.size()<<" "<<m.history.front().size()<<"\n";
    for(auto& row:m.history) dump(row);
    if constexpr(checkpoint){
        auto& state=*m.training;
        auto& opt=state.opt;
        out<<state.rows<<" "<<state.id<<" "<<opt.batch<<" "<<opt.seed<<" "<<opt.rate<<" "
           <<opt.l2<<" "<<opt.balanced<<" "<<opt.classWeights.size()<<"\n";
        dump(opt.classWeights);
        for(auto& layer:state.optim){dump(layer.m);dump(layer.v);}
        // 最後の数値の途中で途切れても、有効な値として読み込まない。
        out<<"END\n";
    }
    check(out.good(),"保存データ生成失敗");
    return writeFile(str(a[1]),out.str());
}
template<bool checkpoint> static Value loadModel(int,Args a){
    auto path=fs::u8path(str(a[0]));
    check(fs::is_regular_file(path) && fs::file_size(path)<=(checkpoint?96:32)*1024*1024,
          checkpoint?"96MiB以下の学習状態ファイルが必要です":"32MiB以下のモデルファイルが必要です");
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
    check(bool(input>>setw(8)>>tag) && tag==(checkpoint?"HNC1":"HNN1"),"未対応のモデル形式です");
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
    if constexpr(checkpoint){
        check(fields==2,"早期終了モデルは再開できません");
        auto& state=m.training.emplace();
        auto& opt=state.opt;
        state.rows=count(1,min(200000,maxCells/width));
        check(state.rows>=c && bool(input>>state.id),"学習状態のデータ情報が不正です");
        opt.batch=count(1,512); opt.seed=count(0,2147483647);
        opt.rate=read(); opt.l2=read(); opt.balanced=count(0,1);
        check(opt.rate>0 && opt.rate<=1 && opt.l2>=0 && opt.l2<=100,"更新条件が不正です");
        int weights=count(0,c);
        check((!opt.balanced || (c && !weights)) && (!weights || weights==c),"クラス重みが不正です");
        opt.classWeights=vectorOf(weights);
        for(double w:opt.classWeights) check(w>0,"クラス重みが不正です");
        for(auto& layer:m.layers){
            auto& adam=state.optim.emplace_back(layer.w.size());
            for(double& v:adam.m) v=read();
            for(double& v:adam.v){v=read();check(v>=0,"Adamの二次モーメントが不正です");}
        }
        check(bool(input>>setw(8)>>tag) && tag=="END","学習状態の終端が不正です");
    }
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
    API("層構成","layer_sizes",layerSizes,1),API("中間特徴","hidden_features",hiddenFeatures,3),
    API("不確実行","uncertain_rows",uncertainRows,3),
    API("統合予測","ensemble_predict",ensemble<Combined::Prediction>,3),
    API("統合確率","ensemble_proba",ensemble<Combined::Probability>,3),
    API("モデル間偏差","ensemble_stddev",ensemble<Combined::Deviation>,3),
    API("クラス一覧","classes",classes,1),API("評価","evaluate",evaluate,3),
    API("学習履歴","history",history,1),API("最良反復","best_epoch",bestEpoch,1),
    API("無作為分割","random_split",holdout<Split::Random>,4),
    API("群別分割","group_split",holdout<Split::Group>,4),
    API("層化分割","stratified_split",holdout<Split::Stratified>,4),API("行抽出","take",takeRows,2),
    API("列抽出","columns",selectColumns,2),
    API("交差分割","kfold",folds<Split::Random>,3),
    API("層化交差分割","stratified_kfold",folds<Split::Stratified>,3),
    API("群別交差分割","group_kfold",folds<Split::Group>,3),
    API("時系列分割","time_series_split",timeSeriesSplit,4),
    API("置換重要度","permutation_importance",permutationImportance,5),
    API("ONNX書出","export_onnx",exportOnnx,2),
    API("保存","save",saveModel<false>,2),API("読込","load",loadModel<false>,1),
    API("学習状態保存","save_checkpoint",saveModel<true>,2),
    API("学習状態読込","load_checkpoint",loadModel<true>,1),
    API("再開判定","can_resume",canResume,1),API("学習再開","resume",resumeModel,4),
    API("解放","release",closeModel,1))
