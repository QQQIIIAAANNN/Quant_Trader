"""資料取得與快取。"""

import truststore

truststore.inject_into_ssl()  # 採用系統信任的憑證，防毒軟體檢查連線時仍可驗證
