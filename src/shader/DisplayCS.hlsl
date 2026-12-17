// shader/DisplayCS.hlsl
Texture2D<float4> DenoisedTexture           : register(t0);
Texture2D<float4> HistoryTexture            : register(t1);
Texture2D<float4> CurrentWorldPosTexture    : register(t2); // 現フレームの座標
Texture2D<float4> PreWorldPosTexture        : register(t3); // 前フレームの座標
Texture2D<float4> RawAccumTexture           : register(t4); // 真値の生パストレース蓄積

RWTexture2D<float4> BackBuffer : register(u0);
RWTexture2D<float4> HistoryUAV : register(u1);

SamplerState LinearSampler : register(s0);

cbuffer DisplayBuffer : register(b0)
{
    int TotalSamples;
    int IsCameraMoving;
    float2 Pad;
    row_major float4x4 ViewProjPrev;  // 前フレームのView-Pro行列
}

// ACES Filmic Tone Mapping(トーンマッピング:白飛びを滑らかに階調化)
float3 aces_tone_map(float3 x)
{
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// shader/DisplayCS.hslsのCSMain関数全体を以下に置き換え
[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint width, height;
    BackBuffer.GetDimensions(width, height);
    if (id.x >= width || id.y >= height)
        return;
    
    // 表示ピクセル中央の正規化UV座標[0,1]
    float2 uv = (float2(id.xy) + 0.5f) / float2(width, height);
    
    uint r_width, r_height;
    CurrentWorldPosTexture.GetDimensions(r_width, r_height);
    
    // ネイティブ解像度(1:1)時はサンプラー補間を排して直接ロード
    float inv_samples = 1.0f / max(1.0f, (float) TotalSamples);
    float denoised_color;
    float raw_color;
    if (r_width == width && r_height == height)
    {
        denoised_color  = DenoisedTexture[id.xy].rgb * inv_samples;
        raw_color = RawAccumTexture[id.xy].rgb * inv_samples;
    }
    else
    {
        // 【TAAU】低解像度のデノイズ画像と生蓄積画像をバイリニア補間でアップサンプリング
        denoised_color = DenoisedTexture.SampleLevel(LinearSampler, uv, 0).rgb * inv_samples;
        raw_color = RawAccumTexture.SampleLevel(LinearSampler, uv, 0).rgb * inv_samples;
    }
    
    float3 final_color = raw_color;

    if (IsCameraMoving == 1)
    {
        // ---------------------------------------------------------------------
        // 【移動中】時間的再投影 (Temporal Reprojection)
        // ---------------------------------------------------------------------
        // レンダリング解像度テクスチャから最近傍でG-Bufferを取得
        // (WorldPosをバイリニア補間すると境界で中間の浮遊座標が発生するためSamplerを使用しない)
        int2 r_pixel = clamp(int2(uv * float2(r_width, r_height)), int2(0, 0), int2(r_width - 1, r_height - 1));
        
        float4 gbuffer = CurrentWorldPosTexture[r_pixel];
        float3 current_pos = gbuffer.xyz;
        float is_specular = gbuffer.w;      // 1.0:鏡/ガラス, 0.0:床/ディフューズ球

        // ワールド座標を前フレームのプロジェクション空間へ変換
        float4 prev_clip = mul(float4(current_pos, 1.0f), ViewProjPrev);
        
        // 画面外や深度異常（空など）の判定
        if (prev_clip.w > 0.0f)
        {
            prev_clip.xyz /= prev_clip.w;   // NDC空間[-1,1]
            
            // UV空間[0,1]への変換
            float2 prev_uv;
            prev_uv.x = prev_clip.x * 0.5f + 0.5f;
            prev_uv.y = -prev_clip.y * 0.5f + 0.5f;
            
            // 画面内に収まっている場合のみ過去の色を取得
            if (prev_uv.x >= 0.0f && prev_uv.x <= 1.0f && prev_uv.y >= 0.0f && prev_uv.y <= 1.0f)
            {
                float3 history_color = HistoryTexture.SampleLevel(LinearSampler, prev_uv, 0).rgb;
                
                // 前フレームのレンダリング解像度座標を取得して幾何遮蔽判定
                uint pr_width, pr_height;
                PreWorldPosTexture.GetDimensions(pr_width, pr_height);
                
                // ----------------------------------------------------
                // 幾何距離による遮蔽判定
                // 再投影先のピクセルが持っていた前フレームのワールド座標を取得
                // 前フレーム座標との幾何遮蔽判定（角での補間崩れを防ぐためLoadで最近傍取得）
                // ----------------------------------------------------
                int2 prev_r_pixel = clamp(int2(prev_uv * float2(pr_width, pr_height)), int2(0, 0), int2(pr_width - 1, pr_height -1));
                float3 prev_history_pos = PreWorldPosTexture[prev_r_pixel].xyz;
                
                // 物体の裏から別の物体が現れたか（距離差が大きいか）を判定
                float pos_diff = length(current_pos - prev_history_pos);
                float disocclude_thresh = (is_specular > 0.5f) ? 1.0f : 0.5f;
                bool is_disoccluded = (pos_diff > disocclude_thresh);
                if (is_disoccluded)
                {
                    // 遮蔽解除時は過去のフレームのゴーストを残さないように現在色を85%優先
                    final_color = lerp(history_color, denoised_color, 0.85f);
                }
                else
                {
                    // 鏡面（Phase2でVirtualHit化するまでの暫定）は現在色の追従率を0.35fへ引き上げる
                    float blend_weight = (is_specular > 0.5f) ? 0.35f : 0.15f;
                    final_color = lerp(history_color, denoised_color, blend_weight);
                }
            }
            else
            {
                // 画面外から新規流入した領域は端の引きずりを防ぐため現在のデノイズ色をそのまま使う
                final_color = denoised_color;
            }
        }
        else
        {
            final_color = denoised_color;
        }
    }
    else
    {
        // ---------------------------------------------------------------------
        // 【静止中】サンプル数に応じた真値へのシームレス・クロスフェード（256サンプルまで）
        // ---------------------------------------------------------------------
        const int CONVERGE_SAMPLES = 256;    // 256サンプルで100%真値パストレースへ移行
        float denoise_weight = saturate(1.0f - (float) TotalSamples / (float)CONVERGE_SAMPLES);
        
        // サンプル数が溜まるにつれてデノイズ画像から真値 raw_colorへ滑らかにバトンタッチ
        float3 current_stage_color = lerp(raw_color, denoised_color, denoise_weight);
        
        // 止まった瞬間のハンドオフ
        const int HANDOFF_SAMPLES = 32; // 32サンプルに達するまでクロスフェード
        if (TotalSamples < HANDOFF_SAMPLES)
        {
            // カメラが止まっているため、前フレームの同じピクセル位置から色を取得
            float3 history_color = HistoryTexture[id.xy].rgb;
            
            // サンプル数が増えるにつれて現在のフレームへの比率を徐々に100%へ引き上げる
            float blend_to_current = (float) TotalSamples / (float) HANDOFF_SAMPLES;
            final_color = lerp(history_color, current_stage_color, blend_to_current);
        }
        else
        {
            // 32サンプル異常たまったら完全な静止画蓄積へ移行
            final_color = current_stage_color;
        }
    }
    
    // 履歴バッファを更新
    HistoryUAV[id.xy] = float4(final_color, 1.0f);
    
    // トーンマッピングとガンマ補正
    float3 mapped = aces_tone_map(final_color);
    float3 srgb = pow(mapped, 1.0f / 2.2f);
    BackBuffer[id.xy] = float4(srgb, 1.0f);
}
