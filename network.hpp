#pragma once
#include "numeric.hpp"
#include <random>
#include <numeric>
#include <optional>
#include <set>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#elif defined(_WIN32) && __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif

using Vec=vector<double>;
using Matrix=vector<Vec>;
constexpr int maxWeights=1000000, maxCells=4000000;
static double finiteValue(double x){
    check(isfinite(x),"数値が発散しました。入力の範囲と学習率を確認してください");
    return x;
}
static Vec readVec(const Value& v,int size){
    check(vectorLength(v)==size,"データの長さが一致しません");
    Vec values;
    values.reserve(size);
    for(int i=0;i<size;++i) values.push_back(element(v,i));
    return values;
}
static Matrix readMatrix(const Value& v,int width=0){
    if(v.type==VALUE_MATRIX){
        int n=v.matrix.rows,p=v.matrix.cols;
        check(n>0 && n<=200000 && p>0 && p<=4096 && n<=maxCells/p,"数値行列のサイズが不正です");
        check(!width || width==p,"特徴量の列数が一致しません");
        Matrix result(n,Vec(p));
        for(int i=0;i<n;++i) for(int j=0;j<p;++j) result[i][j]=matrixElement(v,i,j);
        return result;
    }
    int n=len(v);
    check(n>0 && n<=200000,"行数は1〜200000です");
    if(!width) width=vectorLength(at(v,0));
    check(width>0 && width<=4096 && n<=maxCells/width,"入力は4096列・400万セルまでです");
    Matrix result;
    result.reserve(n);
    for(int i=0;i<n;++i) result.push_back(readVec(at(v,i),width));
    return result;
}
static Value arrayOf(const Vec& values,bool indices=false){
    auto out=hajimu_array();
    for(double x:values){
        auto value=hajimu_number(x);
        value.is_integer=indices;
        hajimu_array_push(&out,value);
    }
    return out;
}
static Value rowsOf(const Matrix& rows,bool indices=false){
    auto out=hajimu_array();
    for(auto& row:rows) hajimu_array_push(&out,arrayOf(row,indices));
    return out;
}

struct Options{
    int epochs=100,batch=32,seed=42,patience=10;
    double rate=0.003,l2=0.0001;
    vector<int> hidden{32,16};
    bool balanced=false,checkpoint=false;
    Vec classWeights;
    bool relu=true;
    Options()=default;
    explicit Options(const Value& settings){
        set<string> seen;
        for(int i=0;i<len(settings);++i){
            auto& row=at(settings,i);
            check(len(row)==2,"設定は [[名前,値],...] です");
            auto key=str(at(row,0));
            auto& v=at(row,1);
            if(key=="hidden" || key=="隠れ層"){
                check(len(v)<=8,"隠れ層は8層までです");
                hidden.clear();
                for(int j=0;j<len(v);++j) hidden.push_back(integer(at(v,j),1,2048));
                key="hidden";
            }else if(key=="checkpoint" || key=="再開可能"){
                check(v.type==VALUE_BOOL,"再開可能には真偽値を指定してください");
                checkpoint=v.boolean; key="checkpoint";
            }else if(key=="class_weight" || key=="クラス重み"){
                if(v.type==VALUE_STRING){
                    check(str(v)=="balanced","クラス重みは balanced または正数の列です");
                    balanced=true;
                }else{
                    int n=vectorLength(v);
                    check(n>=2 && n<=512,"クラスごとに重みを指定してください");
                    classWeights=readVec(v,n);
                    for(double w:classWeights) check(w>0,"重みは正数です");
                }
                key="class_weight";
            }else if(key=="epochs" || key=="反復数"){ epochs=integer(v,1,10000); key="epochs"; }
            else if(key=="batch" || key=="バッチ"){ batch=integer(v,1,512); key="batch"; }
            else if(key=="seed" || key=="乱数種"){ seed=integer(v); key="seed"; }
            else if(key=="patience" || key=="打切り"){ patience=integer(v,1,10000); key="patience"; }
            else if(key=="learning_rate" || key=="学習率"){ rate=num(v); key="learning_rate"; }
            else if(key=="l2" || key=="正則化"){ l2=num(v); key="l2"; }
            else if(key=="activation" || key=="活性化"){
                auto s=str(v);
                check(s=="relu" || s=="tanh","活性化はreluまたはtanhです");
                relu=s=="relu"; key="activation";
            }else throw runtime_error("未知の設定: "+key);
            check(seen.insert(key).second,"設定が重複しています: "+key);
        }
        check(rate>0 && rate<=1 && l2>=0 && l2<=100,"学習率は0超1以下、正則化は0〜100です");
    }
};

// 行末の1列をバイアス用にせず、重みとバイアスを連続した別領域に置く。
struct Layer{
    int in,out;
    Vec w;
    Layer(int a,int b):in(a),out(b),w((a+1)*b){}
    int bias() const{return in*out;}
};
struct Adam{
    Vec grad,m,v;
    explicit Adam(size_t count):grad(count),m(count),v(count){}
    void apply(Layer& l,const Options& opt,int step){
        double scale=opt.rate/(1-pow(0.9,step));
        double adjust=1/(1-pow(0.999,step));
        for(size_t i=0;i<grad.size();++i){
            double g=grad[i]+(int(i)<l.bias()?opt.l2*l.w[i]:0);
            m[i]=0.9*m[i]+0.1*g;
            v[i]=finiteValue(0.999*v[i]+0.001*g*g);
            l.w[i]=finiteValue(l.w[i]-scale*m[i]/(sqrt(v[i]*adjust)+1e-8));
        }
    }
};
static pair<double,double> moments(const Vec& x){
    double mean=0,q=0;
    size_t n=0;
    for(double a:x){double d=a-mean;mean+=d/++n;q+=d*(a-mean);}
    double sd=sqrt(finiteValue(q)/n);
    return {finiteValue(mean),sd>0?sd:1};
}
// 生の訓練表は保存しない。行順や内容の取り違えを検出するための照合値で、
// 改ざん検知や匿名化のためのものではない。
static uint64_t dataId(const Matrix& x,const Vec& y){
    uint64_t id=14695981039346656037ULL;
    auto add=[&](double value){
        uint64_t bits;
        static_assert(sizeof(bits)==sizeof(value));
        memcpy(&bits,&value,sizeof(value));
        for(int j=0;j<8;++j){id=(id^(bits&255))*1099511628211ULL;bits>>=8;}
    };
    for(auto& row:x) for(double v:row) add(v);
    for(double v:y) add(v);
    return id;
}
struct TrainingState{
    int rows=0;
    uint64_t id=0;
    Options opt;
    vector<Adam> optim;
};
struct Network{
    optional<TrainingState> training;
    bool relu=true;
    Vec centers,scales,labels;
    double intercept=0,spread=1;
    vector<Layer> layers;
    Matrix history;
    int best=0;
    int width() const {return int(centers.size());}
    int outputs() const {return labels.empty()?1:int(labels.size());}
    int classId(double y) const {
        auto it=lower_bound(labels.begin(),labels.end(),y);
        check(it!=labels.end() && *it==y,"訓練データにないクラスです");
        return int(it-labels.begin());
    }
    void build(const vector<int>& hidden){
        int w=width(),remaining=maxWeights;
        auto dims=hidden;
        dims.push_back(outputs());
        for(int d:dims){
            check(d>0 && (w+1)<=remaining/d,"パラメータが100万個を超えています");
            remaining-=(w+1)*d;
            layers.emplace_back(w,d);
            w=d;
        }
    }
    // 訓練データの統計量だけをモデルに保存し、検証・推論にも同じ変換を適用。
    void normalize(Matrix& x) const {
        for(auto& row:x) for(int j=0;j<width();++j)
            row[j]=finiteValue((row[j]-centers[j])/scales[j]);
    }
    void encode(Vec& y) const{
        for(double& v:y) v=labels.empty()?finiteValue((v-intercept)/spread):classId(v);
    }
    Matrix forward(const Matrix& x,const vector<int>& order,int start,int n,
                   const Vec* targets=nullptr,double* loss=nullptr,const Vec* weights=nullptr) const{
        Matrix a(layers.size()+1);
        a[0].reserve(n*width());
        for(int i=0;i<n;++i){
            auto& row=x[order[start+i]];
            a[0].insert(a[0].end(),row.begin(),row.end());
        }
        for(size_t k=0;k<layers.size();++k){
            auto& l=layers[k];
            Vec& z=a[k+1];
            z.resize(n*l.out);
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,l.out,l.in,1,
                        a[k].data(),l.in,l.w.data(),l.out,0,z.data(),l.out);
            for(int i=0;i<n;++i){
                double* p=z.data()+i*l.out;
                for(int j=0;j<l.out;++j){
                    double v=finiteValue(p[j]+l.w[l.bias()+j]);
                    p[j]=k+1==layers.size()?v:(relu?max(0.,v):tanh(v));
                }
                if(k+1==layers.size() && !labels.empty()){
                    double peak=*max_element(p,p+l.out),sum=0;
                    // 確率が0に丸められても損失を過小評価しないよう変換前の値を使う。
                    double gap=targets?peak-p[int((*targets)[order[start+i]])]:0;
                    for(int j=0;j<l.out;++j) sum+=(p[j]=exp(p[j]-peak));
                    if(loss) *loss+=(gap+log(sum))*(weights?(*weights)[order[start+i]]:1);
                    for(int j=0;j<l.out;++j) p[j]/=sum;
                }
            }
        }
        return a;
    }
    void update(const Matrix& a,Vec delta,int n,vector<Adam>& optim,const Options& opt,int step){
        for(int k=int(layers.size())-1;k>=0;--k){
            auto& l=layers[k];
            auto& g=optim[k].grad;
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,l.in,l.out,n,1./n,
                        a[k].data(),l.in,delta.data(),l.out,0,g.data(),l.out);
            fill(g.begin()+l.bias(),g.end(),0);
            for(int i=0;i<n;++i) for(int j=0;j<l.out;++j)
                g[l.bias()+j]+=delta[i*l.out+j]/n;
            if(k){
                Vec prev(n*l.in);
                cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,l.in,l.out,1,
                            delta.data(),l.out,l.w.data(),l.out,0,prev.data(),l.in);
                for(size_t i=0;i<prev.size();++i){
                    double v=a[k][i];
                    prev[i]*=relu?double(v>0):1-v*v;
                }
                delta.swap(prev);
            }
            optim[k].apply(l,opt,step);
        }
    }
    double epoch(const Matrix& x,const Vec& y,const vector<int>& order,const Options& opt,
                 vector<Adam>* optim,int& step,const Vec* weights=nullptr){
        double loss=0;
        for(int i=0;i<int(y.size());i+=opt.batch){
            int n=min(opt.batch,int(y.size())-i);
            auto a=forward(x,order,i,n,&y,&loss,weights);
            Vec delta=a.back();
            for(int j=0;j<n;++j){
                double target=y[order[i+j]];
                if(labels.empty()){
                    double z=delta[j]-target;
                    loss+=z*z;
                    delta[j]=2*z;
                }else{
                    int idx=j*outputs()+int(target);
                    delta[idx]-=1;
                    if(weights){
                        double weight=(*weights)[order[i+j]];
                        for(int k=0;k<outputs();++k) delta[j*outputs()+k]*=weight;
                    }
                }
            }
            if(optim) update(a,std::move(delta),n,*optim,opt,++step);
        }
        return finiteValue(loss/y.size());
    }
    Vec trainingWeights(const Vec& y,const Options& opt) const {
        // 訓練集合だけで平均重みを1にする。バッチごとの正規化では単一クラスの
        // バッチで重みが消える。検証損失と評価は元の分布のままとする。
        Vec weights;
        if(opt.balanced || !opt.classWeights.empty()){
            check(!labels.empty(),"クラス重みは分類学習専用です");
            check(opt.balanced || opt.classWeights.size()==labels.size(),"クラス数と重みの数が異なります");
            Vec counts(outputs());
            for(double label:y) ++counts[int(label)];
            check(*min_element(counts.begin(),counts.end())>0,"訓練に必要なクラスがありません");
            Vec relative=opt.classWeights;
            if(opt.balanced){
                for(double count:counts) relative.push_back(1/count);
            }
            const double largest=*max_element(relative.begin(),relative.end());
            for(double& w:relative) w/=largest;
            double total=inner_product(counts.begin(),counts.end(),relative.begin(),0.);
            for(double label:y){
                double w=relative[int(label)]*y.size()/total;
                check(w>0,"クラス重みの比率が大きすぎます");
                weights.push_back(w);
            }
        }
        return weights;
    }
    void continueFit(Matrix& x,Vec& y,int epochs){
        check(training.has_value(),"再開可能なモデルが必要です");
        auto& state=*training;
        const auto& opt=state.opt;
        check(state.rows==int(y.size()) && state.id==dataId(x,y),"訓練データの内容または行順が異なります");
        check(best<=10000-epochs,"累積反復数は10000までです");
        normalize(x); encode(y);
        Vec weights=trainingWeights(y,opt);
        vector<int> order(x.size());
        int step=best*((state.rows+opt.batch-1)/opt.batch);
        // 反復番号ごとに順序を再構築し、乱数器の内部表現をファイルに依存させない。
        for(int i=0;i<epochs;++i){
            seed_seq seed{opt.seed,best};
            mt19937 rng(seed);
            iota(order.begin(),order.end(),0);
            shuffle(order.begin(),order.end(),rng);
            double loss=epoch(x,y,order,opt,&state.optim,step,weights.empty()?nullptr:&weights);
            history.push_back({double(++best),loss});
        }
    }
    void fit(Matrix& x,Vec& y,Matrix& validation,Vec& vy,bool classifier,const Options& opt){
        check(!opt.checkpoint || vy.empty(),"再開可能な学習と検証による早期終了は同時に使えません");
        relu=opt.relu;
        Vec col(x.size());
        for(size_t j=0;j<x.front().size();++j){
            for(size_t i=0;i<x.size();++i) col[i]=x[i][j];
            auto [mean,sd]=moments(col);
            centers.push_back(mean);scales.push_back(sd);
        }
        if(classifier){
            set<double> classes(y.begin(),y.end());
            check(classes.size()>=2 && classes.size()<=512,"クラス数は2〜512です");
            labels.assign(classes.begin(),classes.end());
        }else tie(intercept,spread)=moments(y);
        build(opt.hidden);
        mt19937 rng(opt.seed);
        vector<Adam> optim;
        for(auto& l:layers){
            normal_distribution<double> random(0,sqrt(2./(l.in+l.out)));
            for(int j=0;j<l.bias();++j) l.w[j]=random(rng);
            optim.emplace_back(l.w.size());
        }
        if(opt.checkpoint){
            training.emplace(TrainingState{int(y.size()),dataId(x,y),opt,std::move(optim)});
            continueFit(x,y,opt.epochs);
            return;
        }
        normalize(x); normalize(validation); encode(y); encode(vy);
        Vec weights=trainingWeights(y,opt);
        vector<int> order(x.size()),validOrder(vy.size());
        iota(order.begin(),order.end(),0);iota(validOrder.begin(),validOrder.end(),0);
        double minimum=numeric_limits<double>::infinity();
        vector<Layer> snapshot;
        int step=0;
        for(int e=1;e<=opt.epochs;++e){
            shuffle(order.begin(),order.end(),rng);
            double trainLoss=epoch(x,y,order,opt,&optim,step,weights.empty()?nullptr:&weights);
            history.push_back({double(e),trainLoss});
            if(vy.empty()){ best=e; continue; }
            double valLoss=epoch(validation,vy,validOrder,opt,nullptr,step);
            history.back().push_back(valLoss);
            if(valLoss<minimum){ best=e; minimum=valLoss; snapshot=layers; }
            else if(e-best>=opt.patience) break;
        }
        if(!snapshot.empty()) layers.swap(snapshot);
    }
    Matrix infer(Matrix x,bool proba) const{
        check(!proba || !labels.empty(),"回帰モデルに確率はありません");
        check(!proba || x.size()*outputs()<=maxCells,"確率は400万セルまでです");
        normalize(x);
        vector<int> order(x.size());
        iota(order.begin(),order.end(),0);
        Matrix out;
        for(int i=0;i<int(x.size());i+=256){
            int n=min(256,int(x.size())-i);
            auto batch=forward(x,order,i,n);
            for(int j=0;j<n;++j){
                auto p=batch.back().begin()+j*outputs();
                if(proba) out.emplace_back(p,p+outputs());
                else if(labels.empty()) out.push_back({finiteValue(*p*spread+intercept)});
                else out.push_back({labels[max_element(p,p+outputs())-p]});
            }
        }
        return out;
    }
};
