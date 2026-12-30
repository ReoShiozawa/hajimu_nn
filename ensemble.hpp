#pragma once

static Value layerSizes(int,Args a){
    const auto& m=models.get(a[0]);
    Vec sizes{double(m.width())};
    for(const auto& layer:m.layers) sizes.push_back(layer.out);
    return arrayOf(sizes,true);
}

static Value hiddenFeatures(int,Args a){
    const auto& m=models.get(a[0]);
    check(m.layers.size()>1,"このモデルには隠れ層がありません");
    int layer=integer(a[2],0,int(m.layers.size())-2);
    int width=m.layers[layer].out;
    Matrix x=readMatrix(a[1],m.width());
    check(x.size()*width<=maxCells,"中間特徴は400万セルまでです");
    m.normalize(x);
    vector<int> order(x.size());
    iota(order.begin(),order.end(),0);
    Matrix features;
    features.reserve(x.size());
    for(int i=0;i<int(x.size());i+=256){
        int count=min(256,int(x.size())-i);
        auto batch=m.forward(x,order,i,count);
        auto p=batch[layer+1].begin();
        for(int j=0;j<count;++j,p+=width) features.emplace_back(p,p+width);
    }
    return rowsOf(features);
}

// 上位2クラスの確率差が小さい順に、元の配列に直接使える行番号を返す。
static Value uncertainRows(int,Args a){
    const auto& m=models.get(a[0]);
    check(!m.labels.empty(),"分類モデルが必要です");
    auto x=readMatrix(a[1],m.width());
    int k=integer(a[2],1,int(x.size()));
    auto scores=m.infer(std::move(x),true);
    vector<pair<double,int>> order;
    for(int i=0;i<int(scores.size());++i){
        double high=-1,second=-1;
        for(double p:scores[i]){
            if(p>=high){second=high;high=p;}
            else second=max(second,p);
        }
        order.emplace_back(high-second,i);
    }
    partial_sort(order.begin(),order.begin()+k,order.end());
    Vec ids;
    for(int i=0;i<k;++i) ids.push_back(order[i].second);
    return arrayOf(ids,true);
}

enum class Combined { Prediction, Probability, Deviation };

template<Combined op> static Value ensemble(int,Args a){
    int count=len(a[0]);
    check(count>=1 && count<=64,"モデルを1〜64個指定してください");
    Vec weights=readVec(a[2],count);
    vector<const Network*> members;
    int64_t params=0;
    for(int i=0;i<count;++i){
        auto& model=models.get(at(a[0],i));
        check(weights[i]>=0,"重みは0以上です");
        if(i) check(model.width()==members[0]->width() && model.labels==members[0]->labels,
                    "モデルの入力列数・分類種別・クラス一覧が一致しません");
        members.push_back(&model);
        if(weights[i]>0) for(const auto& layer:model.layers) params+=layer.w.size();
    }
    double scale=*max_element(weights.begin(),weights.end());
    check(scale>0,"正の重みが必要です");
    const auto& ref=*members.front();
    bool classification=!ref.labels.empty();
    check(classification || op!=Combined::Probability,"回帰モデルに確率はありません");
    Matrix x=readMatrix(a[1],ref.width());
    check(x.size()*ref.outputs()<=maxCells && params<=5000000000LL/int64_t(x.size()),
          "予測は400万セル、モデルの総パラメータ数と行数の積は50億までです");

    // 各モデル固有の標準化を適用する。全モデル分の予測行列は保持しない。
    Matrix means(x.size(),Vec(ref.outputs())),sd;
    if constexpr(op==Combined::Deviation) sd=means;
    double total=0;
    for(int k=0;k<count;++k){
        if(!weights[k]) continue;
        double w=weights[k]/scale;
        check(w>0,"重みの比率が大きすぎます");
        double prev=total/(total+w),next=w/(total+w);
        total+=w;
        auto values=members[k]->infer(x,classification);
        for(size_t i=0;i<x.size();++i) for(int j=0;j<ref.outputs();++j){
            double v=values[i][j],mean=means[i][j];
            if constexpr(op==Combined::Deviation){
                double both=sqrt(prev)*sqrt(next);
                sd[i][j]=finiteValue(hypot(sqrt(prev)*sd[i][j],both*v-both*mean));
            }
            means[i][j]=finiteValue(prev*mean+next*v);
        }
    }
    if constexpr(op==Combined::Probability) return rowsOf(means);
    if constexpr(op==Combined::Deviation) return rowsOf(sd);
    Vec out;
    for(const auto& row:means)
        out.push_back(classification?ref.labels[max_element(row.begin(),row.end())-row.begin()]:row[0]);
    return arrayOf(out);
}
