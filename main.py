from gui import DisasterDispatchApp

if __name__ == "__main__":
    app = DisasterDispatchApp()
    app.mainloop()

""" 
{
  "nodes": [
    {"id": 0, "x": 50, "y": 50, "population": 0, "demand": 0},
    {"id": 1, "x": 28, "y": 68, "population": 1200, "demand": 40},
    {"id": 2, "x": 74, "y": 72, "population": 1350, "demand": 45},
    {"id": 3, "x": 30, "y": 24, "population": 900, "demand": 30},
    {"id": 4, "x": 46, "y": 12, "population": 750, "demand": 25},
    {"id": 5, "x": 14, "y": 82, "population": 1050, "demand": 35},
    {"id": 6, "x": 88, "y": 84, "population": 900, "demand": 30},
    {"id": 7, "x": 66, "y": 14, "population": 600, "demand": 20},
    {"id": 8, "x": 72, "y": 32, "population": 450, "demand": 15},
    {"id": 9, "x": 18, "y": 50, "population": 750, "demand": 25},
    {"id": 10, "x": 84, "y": 54, "population": 600, "demand": 20}
  ],
  "edges": [
    {"u": 0, "v": 1, "status": "available"},
    {"u": 0, "v": 9, "status": "available"},
    {"u": 0, "v": 2, "status": "available"},
    {"u": 0, "v": 10, "status": "damaged"},
    {"u": 0, "v": 3, "status": "available"},
    {"u": 0, "v": 8, "status": "available"},
    {"u": 1, "v": 5, "status": "available"},
    {"u": 5, "v": 9, "status": "available"},
    {"u": 1, "v": 9, "status": "damaged"},
    {"u": 2, "v": 6, "status": "available"},
    {"u": 6, "v": 10, "status": "available"},
    {"u": 2, "v": 10, "status": "available"},
    {"u": 3, "v": 4, "status": "available"},
    {"u": 4, "v": 7, "status": "available"},
    {"u": 7, "v": 8, "status": "available"},
    {"u": 3, "v": 8, "status": "blocked"},
    {"u": 1, "v": 2, "status": "available"},
    {"u": 5, "v": 6, "status": "blocked"},
    {"u": 9, "v": 3, "status": "available"},
    {"u": 10, "v": 8, "status": "available"},
    {"u": 10, "v": 7, "status": "damaged"},
    {"u": 9, "v": 4, "status": "blocked"},
    {"u": 1, "v": 3, "status": "damaged"}
  ],
  "seed": 14
} 
"""