// Debug.swift — optional stage hook used by the benchmark tool. Nil in
// production, so the cost is a single optional check per stage.

import Foundation
import MLX

public var perfSink: ((String, MLXArray) -> Void)?
