// 방 사진 이삿짐 견적 화면 ( React )
// FastAPI 서버( http://127.0.0.1:8000/onnx )로 사진을 보내고 견적 결과를 표시한다.
import { useState } from 'react'

function App() {
  const [file, setFile] = useState(null)        // 선택한 사진 파일
  const [preview, setPreview] = useState('')    // 미리보기 주소
  const [result, setResult] = useState(null)    // 서버 견적 결과
  const [loading, setLoading] = useState(false)

  // 파일 선택 시 미리보기
  const onFileChange = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
  }

  // 견적 계산 버튼 : 사진을 FormData 로 서버에 전송
  const onSubmit = async () => {
    if (!file) { alert('사진을 먼저 선택하세요'); return }
    const form = new FormData()
    form.append('file', file)   // 서버 함수의 file: UploadFile 과 이름이 같아야 한다.
    setLoading(true)
    try {
      const res = await fetch('http://127.0.0.1:8000/onnx', { method: 'POST', body: form })
      const data = await res.json()
      setResult(data)
    } catch (err) {
      alert('서버 오류: FastAPI 서버가 켜져 있는지 확인하세요')
    }
    setLoading(false)
  }

  return (
    <div style={{ maxWidth: 520, margin: '40px auto', padding: '0 16px', textAlign: 'center', fontFamily: 'sans-serif' }}>
      <h2>방 사진으로 이삿짐 견적 보기</h2>
      <input type="file" accept="image/*" onChange={onFileChange} />
      {preview && <img src={preview} alt="미리보기" style={{ maxWidth: '100%', marginTop: 16, borderRadius: 8 }} />}
      <div>
        <button onClick={onSubmit} disabled={loading} style={{ marginTop: 16, padding: '10px 24px', fontSize: 16 }}>
          {loading ? '분석 중...' : '견적 계산'}
        </button>
      </div>

      {result && (
        <div style={{ marginTop: 20, textAlign: 'left', fontSize: 17, lineHeight: 1.7 }}>
          <b>감지된 짐</b>
          {Object.keys(result['품목']).length === 0 && <div>감지된 짐이 없습니다</div>}
          {Object.keys(result['품목']).map((name) => (
            <div key={name}>- {name} {result['품목'][name]}개</div>
          ))}
          <br />
          <div>총 부피: {result['총부피']}㎥</div>
          <div>차량 기본요금: {result['차량기본요금'].toLocaleString()}원</div>
          <div>품목 운반비: {result['품목운반비'].toLocaleString()}원</div>
          <div style={{ fontSize: 26, fontWeight: 'bold', marginTop: 8 }}>
            예상 견적: {result['예상견적'].toLocaleString()}원
          </div>
        </div>
      )}
    </div>
  )
}

export default App
