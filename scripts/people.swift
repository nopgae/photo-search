// 얼굴이나 사람이 잡히는 사진의 경로를 적는다 (macOS Vision, 내려받는 모델 없음).
// 쓰는 법: swiftc -O scripts/people.swift -o data/raw/people && data/raw/people data/images data/raw/people.txt
import Foundation
import Vision

let root = URL(fileURLWithPath: CommandLine.arguments[1]).standardizedFileURL
let all = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)!
    .compactMap { $0 as? URL }.filter { $0.pathExtension == "jpg" }.sorted { $0.path < $1.path }
var found: [String] = []
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: all.count) { n in
    autoreleasepool {
        let face = VNDetectFaceRectanglesRequest()
        let body = VNDetectHumanRectanglesRequest()
        body.upperBodyOnly = false
        do { try VNImageRequestHandler(url: all[n]).perform([face, body]) } catch {
            FileHandle.standardError.write("\(all[n].path): \(error)\n".data(using: .utf8)!)
            return
        }
        if !(face.results ?? []).isEmpty || !(body.results ?? []).isEmpty {
            lock.lock(); found.append(String(all[n].standardizedFileURL.path.dropFirst(root.path.count + 1))); lock.unlock()
        }
    }
}
try (found.sorted().joined(separator: "\n") + "\n").write(toFile: CommandLine.arguments[2], atomically: true, encoding: .utf8)
print("사진 \(all.count)장 중 사람이 잡힌 사진 \(found.count)장")
