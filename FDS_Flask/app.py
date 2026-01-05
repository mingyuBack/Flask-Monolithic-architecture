import oracledb
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask import render_template # 상단 import에 추가
app = Flask(__name__)
model_a = None
model_b = None



@app.route('/')
def index():
    # templates/index.html 파일을 화면에 띄웁니다.
    return render_template('index.html')
# 1. DB 연결 설정
conn_config = {
    "user": "FDS_ADMIN",
    "password": "1234", # 실제 비밀번호 확인
    "dsn": "localhost:1521/freepdb1"
}

def get_db_connection():
    return oracledb.connect(**conn_config)

# 2. 서버 시작 시 모델 로드
try:
    model_a = joblib.load('models/engine_a_card_fraud.pkl')
    model_b = joblib.load('models/engine_b_transfer_fraud.pkl')
    print("✅ AI 엔진 A, B 로드 성공!")
except Exception as e:
    print(f"❌ 모델 로드 실패!! 에러 내용: {e}")

# [CREATE] 계좌 생성
@app.route('/api/account', methods=['POST'])
def create_account():
    data = request.json
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = "INSERT INTO FDS_ADMIN.ACCOUNTS (ACCOUNT_ID, USER_NAME, ACCOUNT_NUMBER, BALANCE, RISK_LEVEL) VALUES (FDS_ADMIN.SEQ_ACCOUNT_ID.NEXTVAL, :1, :2, :3, '안심')"
        cursor.execute(sql, (data['user_name'], data['account_number'], data.get('balance', 0)))
        conn.commit()
        return jsonify({"status": "success"}), 201
    finally:
        cursor.close()
        conn.close()

# [CREATE & PREDICT] 송금 발생 및 AI 탐지
@app.route('/api/transfer', methods=['POST'])
def create_transfer():
    if model_b is None:
        return jsonify({"error": "모델이 로드되지 않았습니다."}), 500

    data = request.json
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        # --- 1. AI 탐지용 데이터 13개 컬럼 조립 ---
        # AI 모델이 요구하는 순서와 이름을 정확히 맞춤
        input_df = pd.DataFrame([{
            'step': 1,
            'amount': data['amount'],
            'oldbalanceOrg': data['old_bal'],
            'newbalanceOrig': data['old_bal'] - data['amount'],
            'oldbalanceDest': 0.0,
            'newbalanceDest': 0.0,
            'errorBalanceOrig': 0.0,
            'errorBalanceDest': 0.0,
            'type_CASH_IN': 0,
            'type_CASH_OUT': 0,
            'type_DEBIT': 0,
            'type_PAYMENT': 0,
            'type_TRANSFER': 1
        }])

        # 모델이 요구하는 컬럼 순서로 재정렬
        cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest',
                'newbalanceDest', 'errorBalanceOrig', 'errorBalanceDest', 'type_CASH_IN',
                'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER']
        input_df = input_df[cols]

        # --- 2. AI 예측 수행 ---
        prob = model_b.predict_proba(input_df)[:, 1][0]
        is_fraud = 1 if prob >= 0.1 else 0  # 10% 이상이면 사기 의심

        # --- 3. DB 저장 (TRANSACTIONS) ---
        tx_sql = """
                 INSERT INTO FDS_ADMIN.TRANSACTIONS (TX_ID, SENDER_ACCOUNT_ID, RECEIVER_ACCOUNT_ID, TX_AMOUNT, TX_TYPE)
                 VALUES (FDS_ADMIN.SEQ_TX_ID.NEXTVAL, :1, :2, :3, 'TRANSFER')
                     RETURNING TX_ID INTO :4
                 """
        tx_id_var = cursor.var(int)
        cursor.execute(tx_sql, (data['sender_id'], data['receiver_id'], data['amount'], tx_id_var))
        tx_id = tx_id_var.getvalue()[0]

        # --- 4. DB 저장 (FRAUD_DETECTION_RESULTS) ---
        res_sql = """
                  INSERT INTO FDS_ADMIN.FRAUD_DETECTION_RESULTS (DETECTION_ID, TX_ID, FRAUD_PROBABILITY, IS_FRAUD, DETECTED_ENGINE)
                  VALUES (FDS_ADMIN.SEQ_DETECTION_ID.NEXTVAL, :1, :2, :3, 'ENGINE_B')
                  """
        cursor.execute(res_sql, (tx_id, float(prob), is_fraud))

        conn.commit()
        return jsonify({
            "status": "success",
            "tx_id": tx_id,
            "fraud_probability": f"{prob*100:.2f}%",
            "is_fraud": bool(is_fraud)
        }), 201

    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        cursor.close()
        conn.close()

# [READ] 탐지 기록 조회 API (추가)
@app.route('/api/history', methods=['GET'])
def get_history():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = """
              SELECT T.TX_ID, A.USER_NAME, T.TX_AMOUNT, R.FRAUD_PROBABILITY, R.IS_FRAUD
              FROM FDS_ADMIN.TRANSACTIONS T
                       JOIN FDS_ADMIN.ACCOUNTS A ON T.SENDER_ACCOUNT_ID = A.ACCOUNT_ID
                       JOIN FDS_ADMIN.FRAUD_DETECTION_RESULTS R ON T.TX_ID = R.TX_ID
              ORDER BY T.TX_ID DESC \
              """
        cursor.execute(sql)
        rows = cursor.fetchall()
        return jsonify([{"id":r[0], "user":r[1], "amount":r[2], "prob":f"{r[3]*100:.1f}%", "fraud":bool(r[4])} for r in rows])
    finally:
        cursor.close()
        conn.close()

# [UPDATE] 관리자 사기 상태 업데이트 API
# 주소의 시작과 끝, <int:tx_id> 부분을 로그와 똑같이 맞춰야 합니다.
@app.route('/api/history/<int:tx_id>', methods=['PUT'])
def update_fraud_status(tx_id):
    data = request.json
    new_status = data.get('is_fraud')

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # 오라클 DB 업데이트 쿼리
        sql = """
              UPDATE FDS_ADMIN.FRAUD_DETECTION_RESULTS
              SET IS_FRAUD = :1
              WHERE TX_ID = :2 \
              """
        cursor.execute(sql, (new_status, tx_id))
        conn.commit()

        # 로그에 성공 여부 출력
        print(f"✅ 서버 측 응답: TX_ID {tx_id} 상태를 {new_status}로 변경함")
        return jsonify({"status": "success"}), 200
    except Exception as e:
        print(f"❌ DB 업데이트 실패: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        cursor.close()
        conn.close()
# [DELETE] 관리자가 특정 탐지 기록을 목록에서 삭제
@app.route('/api/history/<int:tx_id>', methods=['DELETE'])
def delete_history(tx_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # 1. 탐지 결과 테이블에서 먼저 삭제 (외래키 관계 고려)
        sql_res = "DELETE FROM FDS_ADMIN.FRAUD_DETECTION_RESULTS WHERE TX_ID = :1"
        cursor.execute(sql_res, (tx_id,))

        # 2. (선택사항) 거래 테이블에서도 삭제하거나 상태만 변경
        # 여기서는 탐지 결과 기록만 삭제하는 것으로 진행합니다.

        conn.commit()
        print(f"✅ 거래 ID {tx_id}의 탐지 기록이 삭제되었습니다.")
        return jsonify({"status": "success", "message": "삭제 완료"}), 200
    except Exception as e:
        print(f"❌ 삭제 에러: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        cursor.close()
        conn.close()






if __name__ == '__main__':
    app.run(debug=True)

