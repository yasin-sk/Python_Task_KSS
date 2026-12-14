from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Student Management System")


# Request body for creating/updating a student (no id; the server assigns it)
class StudentCreate(BaseModel):
    name: str = Field(..., min_length=1, examples=["Rahul"])
    age: int = Field(..., gt=0, examples=[21])
    course: str = Field(..., min_length=1, examples=["Python"])
    marks: float = Field(..., ge=0, le=100, examples=[85])


# Full student record stored in memory
class Student(StudentCreate):
    id: int


# In-memory storage
students: list[Student] = []
next_id: int = 1


def find_student(student_id: int) -> Student:
    for student in students:
        if student.id == student_id:
            return student
    raise HTTPException(status_code=404, detail="Student not found")


@app.post("/students", status_code=201)
def add_student(data: StudentCreate):
    global next_id
    student = Student(id=next_id, **data.model_dump())
    students.append(student)
    next_id += 1  # IDs are never reused, so duplicates cannot occur
    return {"message": "Student added successfully"}


@app.get("/students")
def get_all_students() -> list[Student]:
    return students


@app.get("/students/{id}")
def get_student(id: int) -> Student:
    return find_student(id)


@app.put("/students/{id}")
def update_student(id: int, data: StudentCreate):
    student = find_student(id)
    student.name = data.name
    student.age = data.age
    student.course = data.course
    student.marks = data.marks
    return {"message": "Student updated successfully", "student": student}


@app.delete("/students/{id}")
def delete_student(id: int):
    student = find_student(id)
    students.remove(student)
    return {"message": "Student deleted successfully"}